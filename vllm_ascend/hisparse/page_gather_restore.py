"""Bounded whole-page restore through the existing mapped-Host gather kernel."""
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from vllm_ascend.ops.triton.hisparse import gather_rows_kernel

_CAPACITY = 4096
_MIN_PAGES = 64
_MAX_ASYNC_SEGMENTS = 16
_INT32_MAX = np.iinfo(np.int32).max


@dataclass
class _Layer:
    source: torch.Tensor
    destination: torch.Tensor
    mapping: object
    address: int
    host_pages: int
    resident_pages: int
    page_bytes: int
    stride_bytes: int
    source_index: int


class PageGatherRestore:
    """Own all descriptors until their same-stream completion, including errors.

    The caller retains Core's existing Host-write/import dependencies and invokes
    this only from its ordinary _restore_pages entry point on every rank.
    """

    def __init__(self, worker, *, capacity=_CAPACITY):
        self.worker = worker
        self.capacity = capacity
        self.layers = []
        self.pending = deque()
        self.inflight = None
        self.failed = False
        self.streams = []
        self.enabled = False
        self.submissions = 0
        self._stage = None
        self._stage_capacity = min(1024, capacity)
        self._stats_file = None
        self._second = None
        self._writer_stream = None
        self.pipeline = True
        self._lanes = []
        if capacity <= 0:
            raise ValueError("Page gather capacity must be positive")
        for cache, source, destination in zip(
            worker.cache_handles, worker.host_caches, worker.resident_caches, strict=True
        ):
            pool = cache.runtime.registered_host_pool
            mapping = getattr(pool, "_hisparse_registration", None)
            if mapping is None or not getattr(mapping, "_a5_shared_cpu_mapping", False):
                return
            row_bytes = destination.shape[-1] * destination.element_size()
            block = worker.kernel_block_size
            page_bytes = block * row_bytes
            stride_bytes = destination.stride(0) * destination.element_size()
            if (destination.ndim != 3 or destination.shape[1] != block
                    or destination.stride(1) * destination.element_size() != row_bytes
                    or destination.stride(2) != 1
                    or stride_bytes < page_bytes
                    or source.ndim != 2 or not source.is_contiguous()
                    or source.shape[1] * source.element_size() != row_bytes
                    or source.shape[0] % block
                    or source.shape[0] // block > _INT32_MAX
                    or destination.shape[0] > _INT32_MAX
                    or destination.device != mapping.device):
                return
            self.layers.append(_Layer(
                source, destination.view(torch.uint8), mapping,
                mapping.address_of(source), source.shape[0] // block,
                destination.shape[0], page_bytes, stride_bytes,
                cache.runtime.resident_source_index,
            ))
        if not self.layers:
            return
        if any(layer.source_index < 0 for layer in self.layers):
            raise ValueError("Negative resident source index")
        self.groups = sorted({layer.source_index for layer in self.layers})
        self.group_rows = {group: row + 1 for row, group in enumerate(self.groups)}
        self.enabled = True

    def warmup(self):
        if not self.enabled:
            return
        # Compile once per actual geometry before requests: count=0 never touches KV.
        device = self.layers[0].destination.device
        plan = torch.zeros((1 + len(self.groups), self.capacity), dtype=torch.int32, device=device)
        count = torch.zeros((1,), dtype=torch.int32, device=device)
        stream = torch.accelerator.current_stream()
        if stream not in self.streams:
            self.streams.append(stream)
        self.inflight = [plan, count]
        if all(l.page_bytes == 128 * 656 and l.source.device.type == "cpu"
               and l.mapping.host_address <= l.source.data_ptr()
               and l.mapping.address_of(l.source) == l.address
               for l in self.layers):
            # Persistent allocation. Only the dedicated restore stream writes to it.
            self._stage = torch.empty((self._stage_capacity, 128 * 656),
                                      device=device, dtype=torch.uint8)
            self._second = torch.empty_like(self._stage)
            self._writer_stream = torch.Stream(device=device)
            self.streams.append(self._writer_stream)
            # Spread queued copy descriptors across streams, not across
            # independent transfers. The first copy inherits all entry waits.
            self._lanes = [torch.Stream(device=device) for _ in range(7)]
            self._compute_stream = stream
            if len(set([stream, self._writer_stream, *self._lanes])) != 9:
                raise RuntimeError("Expected distinct recovery and compute streams")
            self.streams.extend(self._lanes)
        try:
            for layer in self.layers:
                self._launch(layer, plan, count)
                if self._stage is not None:
                    self._scatter(layer, plan, count)
            stream.synchronize()
        except BaseException:
            self.failed = True
            raise
        self.inflight = None

    def _launch(self, layer, plan, count):
        source = plan[0]
        destination = plan[self.group_rows[layer.source_index]]
        gather_rows_kernel[(16, 1)](
            layer.address, layer.destination, source, destination, count,
            destination, destination, count,
            HOST_ROWS=layer.host_pages, HOT_ROWS=layer.resident_pages,
            ROW_BYTES=layer.page_bytes, HOT_BLOCK=1,
            HOT_STRIDE_BYTES=layer.stride_bytes, TOP_K=self.capacity,
            ATTENTION_BLOCK=1, HAS_ATTENTION=False, HAS_STATE=False,
            BLOCK=1024, PARALLEL_COLUMNS=16,
        )

    def _scatter(self, layer, plan, count, stage=None):
        destination = plan[self.group_rows[layer.source_index]]
        gather_rows_kernel[(48, 1)](
            (self._stage if stage is None else stage).data_ptr(), layer.destination, plan[0], destination, count,
            destination, destination, count,
            HOST_ROWS=self._stage_capacity, HOT_ROWS=layer.resident_pages,
            ROW_BYTES=layer.page_bytes, HOT_BLOCK=1,
            HOT_STRIDE_BYTES=layer.stride_bytes, TOP_K=self.capacity,
            ATTENTION_BLOCK=1, HAS_ATTENTION=False, HAS_STATE=False,
            BLOCK=8192, PARALLEL_COLUMNS=48,
        )

    def _staged_plan(self, host, resident, stream):
        if (self._stage is None or stream != getattr(self.worker, "_restore_stream", None)
                or any(not getattr(x.mapping, "_a5_shared_cpu_mapping", False)
                       for x in self.layers)):
            return None, 0
        # The tail may have been requested first. Keep its destination paired.
        perm = np.argsort(host, kind="stable")
        ids = host[perm]
        diffs = np.diff(ids)
        runs = int(1 + np.count_nonzero(diffs != 1))
        if np.any(diffs == 0):
            return None, runs
        base = np.asarray([x.source.data_ptr() for x in self.layers], dtype=np.int64)
        page = self._stage.shape[1]
        scratch = self._stage.data_ptr()
        rows = resident[perm]
        segments = []
        for i in range(0, len(ids), self._stage_capacity):
            chunk = ids[i:i + self._stage_capacity]
            cuts = np.r_[0, np.flatnonzero(np.diff(chunk) != 1) + 1]
            lengths = np.diff(np.r_[cuts, len(chunk)]) * page
            # No reads, even of padding, outside the referenced host pages.
            src = torch.from_numpy(base[:, None] + chunk[cuts] * page)
            dst = torch.from_numpy(scratch + cuts.astype(np.int64) * page)
            sizes = torch.from_numpy(lengths.astype(np.int64))
            # Limit each SDMA submission, not the whole restore. Keep the
            # offsets within this page chunk and share one scatter plan.
            if sizes.numel() <= _MAX_ASYNC_SEGMENTS:
                parts = ((src.unbind(), dst, sizes),)
            else:
                parts = tuple(
                    (sources.unbind(), targets, lengths_part)
                    for sources, targets, lengths_part in zip(
                        src.split(_MAX_ASYNC_SEGMENTS, dim=1),
                        dst.split(_MAX_ASYNC_SEGMENTS),
                        sizes.split(_MAX_ASYNC_SEGMENTS),
                        strict=True,
                    )
                )
            segments.append(parts)
        return (rows, segments), runs

    def try_restore(self, transfers):
        if self.failed:
            raise RuntimeError("Page gather submission failed; restart this worker")
        # Drain after every call, including empty/small batches, without host waits.
        try:
            while self.pending and self.pending[0][0].query():
                self.pending.popleft()
        except BaseException:
            self.failed = True
            raise
        if not self.enabled or len(transfers) < _MIN_PAGES:
            return False
        if self.worker.backend.is_current_stream_capturing():
            raise RuntimeError("Page restore cannot execute inside graph capture")
        count = len(transfers)
        host_pages = np.fromiter(
            (t.host_block_id for t in transfers), dtype=np.int64, count=count)
        resident = np.asarray([t.resident_block_ids for t in transfers], dtype=np.int64)
        if resident.ndim != 2 or resident.shape[0] != count:
            raise ValueError("Page gather requires a rectangular resident map")
        if max(self.groups) >= resident.shape[1]:
            raise ValueError("Page gather resident source column is missing")
        intervals = []
        # All validation and host planning happen before any H2D or gather submit.
        for layer in self.layers:
            ids = resident[:, layer.source_index]
            if (np.any(host_pages < 0) or np.any(host_pages >= layer.host_pages)
                    or np.any(ids < 0) or np.any(ids >= layer.resident_pages)
                    or layer.mapping.closed):
                raise ValueError("Page gather source, destination, or mapping is invalid")
            end = layer.destination.data_ptr() + (
                layer.resident_pages - 1) * layer.stride_bytes + layer.page_bytes
            if end > np.iinfo(np.int64).max:
                raise ValueError("Page gather destination address would overflow int64")
            starts = layer.destination.data_ptr() + ids * layer.stride_bytes
            intervals.append((starts, np.full(count, layer.page_bytes, dtype=np.int64)))
        starts = np.concatenate([x[0] for x in intervals])
        lengths = np.concatenate([x[1] for x in intervals])
        order = np.argsort(starts)
        if np.any(starts[order][1:] < (starts + lengths)[order][:-1]):
            raise ValueError("Page gather destinations overlap")

        stream = torch.accelerator.current_stream()
        staged, runs = self._staged_plan(host_pages, resident, stream)
        limit = self._stage_capacity if staged is not None else self.capacity
        if staged is not None:
            resident, descriptors = staged
        batches = []
        for start in range(0, count, limit):
            size = min(limit, count - start)
            plan = torch.full((1 + len(self.groups), self.capacity), -1, dtype=torch.int32)
            array = plan.numpy()
            array[0, :size] = (np.arange(size, dtype=np.int32) if staged is not None
                               else host_pages[start:start + size])
            for group in self.groups:
                array[self.group_rows[group], :size] = resident[start:start + size, group]
            batches.append((plan, torch.tensor([size], dtype=torch.int32)))

        if stream not in self.streams:
            self.streams.append(stream)
        owners = [batches, staged, self._stage]
        # Strong ownership established before the first possibly asynchronous call.
        self.inflight = owners
        try:
            device_batches = []
            for plan, size in batches:
                device_plan = plan.to(self.layers[0].destination.device, non_blocking=True)
                owners.append(device_plan)
                device_size = size.to(device_plan.device, non_blocking=True)
                owners.append(device_size)
                device_batches.append((device_plan, device_size))
            # Ordered lanes own SDMA, the writer owns both scatters.
            # Entry is ordered after Host visibility and device plan upload.
            pipe = staged is not None and self.pipeline and self._second is not None
            if pipe:
                writer = self._writer_stream
                if stream in (self._compute_stream, writer, *self._lanes):
                    raise RuntimeError('Restore must use a dedicated stream')
                shift = self._second.data_ptr() - self._stage.data_ptr()
                starts = [tuple(dst + shift for _, dst, _ in parts)
                          for parts in descriptors]
                owners.extend([self._second, starts])
                # Each event is recorded only once and retained until the
                # original completion event. Never re-record a pending event.
                consumed = [None, None]
                index = 0
                # A single piece per layer needs no extra stream switches.
                lanes = [stream] + self._lanes if runs > 1 else [stream]
                last_ready = None
            # Layer order is unchanged; every page pair is copied exactly once.
            for layer_idx, layer in enumerate(self.layers):
                for j, (plan, size) in enumerate(device_batches):
                    if staged is None:
                        self._launch(layer, plan, size)
                    elif pipe:
                        slot = index & 1
                        lane = lanes[index % len(lanes)]
                        # Serial dependency bounds per-stream queue pressure
                        # without changing the global order or reusing a slot early.
                        with lane:
                            if len(lanes) > 1 and last_ready is not None:
                                lane.wait_event(last_ready)
                            if consumed[slot] is not None:
                                lane.wait_event(consumed[slot])
                            ready = torch.Event()
                            done = torch.Event()
                            owners.extend((ready, done))
                            # Publish the slot only after its final segment.
                            for part, (src, dst, sizes) in enumerate(descriptors[j]):
                                torch.ops._C_ascend.swap_blocks_batch(
                                    src[layer_idx], starts[j][part] if slot else dst,
                                    sizes, 0, prefer_small_async=True)
                            ready.record(lane)
                            last_ready = ready
                        writer.wait_event(ready)
                        with writer:
                            self._scatter(layer, plan, size, self._second if slot else self._stage)
                            done.record(writer)
                        consumed[slot] = done
                        index += 1
                    else:
                        # PTA submits small descriptors and Triton on this same stream.
                        for src, dst, sizes in descriptors[j]:
                            torch.ops._C_ascend.swap_blocks_batch(
                                src[layer_idx], dst, sizes, 0, prefer_small_async=True)
                        self._scatter(layer, plan, size)
            if pipe:
                # The last writer event covers all earlier writes on its stream.
                stream.wait_event(consumed[(index - 1) & 1])
            completion = torch.Event()
            completion.record(stream)
            self.pending.append((completion, owners))
            ahead = len(getattr(self.worker, "_pending_transfer_events", ()))
            self.worker._record_transfer_completion(transfers, stream=stream)
        except BaseException:
            # Do not retry, publish success, or release potentially consumed indices.
            self.failed = True
            raise
        self.inflight = None
        self.submissions += 1
        try:
            if self.submissions == 1:
                print("HISPARSE_PAGE_GATHER_ACTIVE",
                      {"pages": count, "layers": len(self.layers), "chunks": len(batches)},
                      flush=True)
            if self._stats_file is None:
                import os, time
                self._stats_file = open(
                    f"/work/stage-{os.getpid()}-{time.time_ns()}.csv", "x", buffering=1)
                self._stats_file.write("time_ns,pages,runs,staged,chunks,writer,parts,sdma_calls,lanes,ahead\n")
            if self._stats_file is not False:
                import time
                parts = [len(x) for x in descriptors] if staged is not None else []
                layout = ":".join(map(str, parts))
                calls = sum(parts) * len(self.layers)
                width = len(lanes) if pipe else 1
                self._stats_file.write(f"{time.time_ns()},{count},{runs},{int(staged is not None)},"
                                       f"{len(batches)},{int(self.worker.is_host_writer)},{layout},{calls},{width},{ahead}\n")
        except (OSError, ValueError):
            self._stats_file = False
        return True

    def close(self):
        # Core releases mapped storage next; follower ranks also need this drain.
        for stream in self.streams:
            stream.synchronize()
        if self._stats_file:
            try:
                self._stats_file.close()
            except (OSError, ValueError):
                pass
        self._stats_file = None
        self._stage = None
        self._second = None
        self._writer_stream = None
        self._lanes.clear()
        self.pending.clear()
        self.inflight = None
