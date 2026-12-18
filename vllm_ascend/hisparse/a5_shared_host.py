"""Same-container TP Host storage with explicit hugepages and native AIV maps."""

import mmap
import os
from pathlib import Path

import torch


class A5SharedHostRegion:
    def __init__(self, tensor_sizes, *, group=None):
        from vllm_ascend.hisparse.host_pool import MappedHostTensor, _shared_owners
        from vllm_ascend.device.device_config import is_950

        if not is_950():
            raise RuntimeError("Native shared hugepage mapping requires Ascend 950")
        if not tensor_sizes or any(size <= 0 for size in tensor_sizes):
            raise ValueError("Shared Host tensors must be nonempty")
        size = ((sum(tensor_sizes) + 1024**3 - 1) // (1024**3)) * 1024**3
        leader = group is None or group.rank_in_group == 0
        descriptor = None
        self.fd = None
        self.storage = None
        self.base_tensor = None
        if leader:
            try:
                hugepages = Path("/sys/kernel/mm/hugepages/hugepages-2048kB")
                free = int((hugepages / "free_hugepages").read_text())
                reserved = int((hugepages / "resv_hugepages").read_text())
                if size > max(0, free - reserved) * 2**21:
                    raise ValueError(
                        f"Shared pool needs {size // 2**30}GiB of preallocated "
                        f"2MiB HugeTLB pages; only {(free - reserved) / 512:.1f}GiB free"
                    )
                self.fd = os.memfd_create(
                    "hisparse-a5-host", os.MFD_CLOEXEC | os.MFD_HUGETLB | (21 << 26)
                )
                os.ftruncate(self.fd, size)
                descriptor = (os.getpid(), self.fd, size, None)
            except Exception as error:
                descriptor = (None, None, size, str(error))
        if group is not None:
            descriptor = group.broadcast_object(descriptor, src=0)
        pid, fd, allocated_size, error = descriptor
        if error:
            raise RuntimeError(f"A5 shared hugepage allocation failed: {error}")
        if allocated_size != size:
            raise RuntimeError("Shared Host pool size differs between TP ranks")
        local_error = None
        try:
            if not leader:
                self.fd = os.open(f"/proc/{pid}/fd/{fd}", os.O_RDWR | os.O_CLOEXEC)
            self.storage = mmap.mmap(
                self.fd, size,
                flags=mmap.MAP_SHARED | mmap.MAP_POPULATE,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            self.base_tensor = torch.frombuffer(self.storage, dtype=torch.int8)
            mapping = MappedHostTensor(self.base_tensor)
            mapping._a5_shared_cpu_mapping = True
            self.base_tensor._hisparse_registration = mapping
        except Exception as error:
            local_error = str(error)
        failures = torch.tensor([local_error is not None], dtype=torch.int32)
        if group is not None:
            group.cpu_all_reduce_(failures)
        if failures.item():
            raise RuntimeError(f"A5 shared native mapping failed: {local_error or 'another TP rank'}")
        self.base_tensor._hisparse_shared_owner = self
        _shared_owners.append(self.base_tensor)
        if group is not None:
            group.barrier()
        print(
            "A5_SHARED_HUGETLB_NATIVE_MAP",
            {"rank": group.rank_in_group if group is not None else 0,
             "physical_allocator_rank": 0, "pool_bytes": size,
             "host_address": mapping.host_address, "device_address": mapping.device_ptr,
             "memfd_inode": os.fstat(self.fd).st_ino},
            flush=True,
        )

    def cleanup(self):
        pass
