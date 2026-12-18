# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend worker ownership, selected by the external connector factory."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import current_thread

import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as _core

from vllm_ascend.hisparse.backend import initialize_worker_dma
from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager, uses_memfabric_pd
from vllm_ascend.utils import vllm_version_is


class _RestoreSubmissionContext:
    """Only the background submitter touches this context and its completion.

    KV tensors/mappings stay strongly owned by PageGatherRestore. This is not a
    worker copy: no Core descriptor pools, spill queues or step state are shared.
    """

    def __init__(self, worker):
        self.backend = worker.backend
        self.is_host_writer = worker.is_host_writer
        self._restore_stream = worker._restore_stream
        self.completion = None
        self.failed = None
        self.submissions = 0

    def _record_transfer_completion(self, transfers, *, stream):
        if self.completion is not None:
            raise RuntimeError("C1 restore recorded completion twice")
        event = torch.Event()
        event.record(stream)
        self.completion = event, tuple(t.transfer_id for t in transfers)


class AscendHiSparseConnectorWorker(_core.HiSparseConnectorWorker):
    def initialize(
        self,
        cache_handles,
        cache_layer_names,
        max_num_reqs,
        host_num_blocks,
        device,
        pinned_host_pools,
        *,
        shared_host_region=None,
        is_host_writer=True,
        host_leader_rank=0,
    ):
        pool = cache_handles[0].runtime.host_pool
        manager = None
        if shared_host_region is not None or uses_memfabric_pd(pool.vllm_config.kv_transfer_config):
            manager = AscendHiSparseOffloadManager.from_host_pool(pool)
            is_host_writer = manager.is_host_writer
        host_leader_kwargs = {} if vllm_version_is("0.34.0") else {"host_leader_rank": host_leader_rank}
        super().initialize(
            cache_handles,
            cache_layer_names,
            max_num_reqs,
            host_num_blocks,
            device,
            pinned_host_pools,
            shared_host_region=None,
            is_host_writer=is_host_writer,
            **host_leader_kwargs,
        )
        self.cache_layer_names = tuple(cache_layer_names)
        self.shared_host_region = manager.shared_region if manager is not None else None
        self._host_write_sync = (
            torch.zeros(1, dtype=torch.int32, device=device) if self.shared_host_region is not None else None
        )

    def start_step(self, metadata, request_state_indices, request_ids=None, num_tokens=0):
        super().start_step(metadata, request_state_indices, request_ids, num_tokens)
        if self.is_host_writer and (metadata.row_mirrors or
            (metadata.command and any(t.restore for t in metadata.command.page_transfers))):
            # CPU-only counters after worker updates. No request IDs or tensor reads.
            import time
            import os
            if not hasattr(self, "_residency_log"):
                self._residency_log = open(f"/work/residency-{os.getpid()}.csv", "x", buffering=1)
                self._residency_log.write("time_ns,requests,tokens,all_resident,restore_pages,updates,source_ids\n")
            transfers = metadata.command.page_transfers if metadata.command else ()
            pages = sum(t.restore for t in transfers)
            self._residency_log.write(
                f"{time.time_ns()},{len(metadata.row_mirrors)},{num_tokens},"
                f"{int(metadata.all_context_pages_resident)},{pages},"
                f"{len(metadata.residency_updates)},{len(metadata.source_block_ids)}\n"
            )

    def _init_dma(self):
        super()._init_dma()
        initialize_worker_dma(self)

        from .page_gather_restore import PageGatherRestore
        self._page_gather_restore = PageGatherRestore(self)
        self._page_gather_restore.warmup()
        # Separate stream on every TP worker, including shared-host followers.
        self._restore_stream = torch.Stream(device=torch.accelerator.current_stream().device)
        self._restore_context = _RestoreSubmissionContext(self)
        # Bind once, before any restore; never replace streams or copy the worker.
        self._page_gather_restore.worker = self._restore_context
        self._restore_executor = None
        # Main-thread-owned FIFO; the submitter returns completions via Futures.
        self._restore_futures = deque()
        self._restore_poll_error = None
        self._restore_shutdown_started = False
        self._restore_shutdown_done = False

    def _enqueue_row_dma(self, layer_indices, ready_event=None):
        """Prepare the same small Decode Target descriptors across all layers."""
        n = len(layer_indices)
        m = len(self._row_mirrors)
        # Keep draft-only, per-layer, mixed/partial, large and no-op paths in Core.
        if (
            not self.is_host_writer
            or not 1 <= m <= 12
            or not 1 <= self._row_mirror_num_rows <= 12
            or not isinstance(layer_indices, tuple)
            or n < 16
            or n + len(self._draft_layers) != len(self.cache_handles)
            or any(
                i >= len(self.cache_handles) or i < 0 or i in self._draft_layers
                or (j and layer_indices[j - 1] >= i)
                for j, i in enumerate(layer_indices)
            )
        ):
            return super()._enqueue_row_dma(layer_indices, ready_event=ready_event)

        # Read live pointers every time, just as Core does. No address or view
        # survives a cache rebind. The arrays are small, CPU-only int64 metadata.
        block = self.kernel_block_size
        starts = self._row_mirror_source_starts
        dest = self._row_mirror_destination_starts[:, None]
        rows = self._row_mirror_counts[:, None]
        geometry = []
        for i in layer_indices:
            column = self.cache_handles[i].runtime.resident_source_index
            if column < 0 or column >= starts.shape[1]:
                return super()._enqueue_row_dma(layer_indices, ready_event=ready_event)
            src, dst = self.resident_caches[i], self.host_caches[i]
            item = src.element_size()
            geometry.append((
                column, src.shape[0], dst.shape[0], src.data_ptr(), dst.data_ptr(),
                src.stride(0) * item, src.shape[-1] * item,
            ))
        col, blocks, limit, base, target, stride, width = np.asarray(
            geometry, dtype=np.int64
        ).T
        pages, offsets = np.divmod(starts[:, col], block)
        if (
            np.any(pages < 0) or np.any(pages >= blocks)
            or np.any(rows <= 0) or np.any(rows > block - offsets)
            or np.any(dest < 0) or np.any(dest > limit - rows)
        ):
            # Have Core raise its original diagnostic in the same order.
            return super()._enqueue_row_dma(layer_indices, ready_event=ready_event)

        # Flatten in mirror-major, layer-minor order, as for Core's strided
        # descriptor slices. Only the occupied prefix of a pooled buffer is ours.
        count = m * n
        descriptors = self._acquire_dma_descriptors(count)
        descriptors.src_np[:count] = (base + pages * stride + offsets * width).ravel()
        descriptors.dst_np[:count] = (target + dest * width).ravel()
        descriptors.sizes_np[:count] = (rows * width).ravel()
        # Do not retry a partially submitted transfer, change streams, or
        # release descriptors. Core owns the event and deferred reclamation.
        self._submit_dma_descriptors(descriptors, count, ready_event=ready_event)

    def _check_restore_failure(self):
        # Inspect *all* finished submissions: an earlier device event need not
        # have completed when a later CPU submission fails. Never consume/retry
        # a failed Future, and surface it before draining Core's update queues.
        if self._restore_poll_error is not None:
            raise self._restore_poll_error
        for future in self._restore_futures:
            if future.done():
                future.result()

    def _restore_pages(self, transfers):
        if self._restore_shutdown_started:
            raise RuntimeError("C1 restore worker is shutting down")
        self._check_restore_failure()
        owner = self._page_gather_restore
        mapping = None
        if self.shared_host_region is not None and not self.is_host_writer:
            mapping = self.shared_host_region.base_tensor._hisparse_registration
        # _MIN_PAGES is 64 in this C overlay. Even small/empty try_restore()
        # mutates owner.pending, so only the submitter may call it after warmup.
        if len(transfers) >= 64 and owner.enabled:
            compute = torch.accelerator.current_stream()
            if self._restore_stream == compute:
                raise RuntimeError("Restore must use a dedicated stream")
            if self.backend.is_current_stream_capturing():
                raise RuntimeError("Page restore cannot execute inside graph capture")
            # Snapshot the submission container and record dependencies here,
            # before the main thread can enqueue unrelated forward work.
            transfers = tuple(transfers)
            ready = torch.Event()
            ready.record(compute)
            if self._restore_executor is None:
                self._restore_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="HiSparseC1Restore")
            future = self._restore_executor.submit(
                self._submit_restore, transfers, ready, mapping)
            # Retain the inputs/event/mapping until device completion, not merely
            # until Python submission returns. Only this thread owns the FIFO.
            self._restore_futures.append(future)
            self._enqueued_transfer_ids.extend(t.transfer_id for t in transfers)
            return
        with self.backend.host_to_device_dma(mapping):
            super()._restore_pages(transfers)

    def _submit_restore(self, transfers, ready, mapping):
        context = self._restore_context
        if context.failed is not None:
            raise RuntimeError("C1 restore failed; restart this worker") from context.failed
        try:
            # Device/stream state is thread-local; never inherit the main thread's.
            torch.npu.set_device(self._restore_stream.device)
            with self._restore_stream:
                if torch.accelerator.current_stream() != self._restore_stream:
                    raise RuntimeError("Restore stream selection failed")
                self._restore_stream.wait_event(ready)
                with self.backend.host_to_device_dma(mapping):
                    context.completion = None
                    if not self._page_gather_restore.try_restore(transfers):
                        raise RuntimeError("Selected restore did not submit")
                    if context.completion is None:
                        raise RuntimeError("C1 restore did not record completion")
                completion = context.completion
                context.completion = None
                context.submissions += 1
                if context.submissions == 1:
                    print("HISPARSE_C1_BACKGROUND_ACTIVE", {
                        "pages": len(transfers), "writer": int(context.is_host_writer),
                        "thread": current_thread().name,
                    }, flush=True)
                return (*completion, (transfers, ready, mapping))
        except BaseException as exc:
            # No Core fallback after any attempted submission. Keep owner,
            # inflight descriptors and the failed Future until a safe shutdown.
            context.failed = exc
            raise

    def take_transfer_updates(self):
        self._check_restore_failure()
        enqueued, completed = super().take_transfer_updates()
        # Restore and spill streams are independent. A pending restore must not
        # hide a completed spill in Core's main-thread-only completion queue.
        while self._restore_futures and self._restore_futures[0].done():
            event, ids, keepalive = self._restore_futures[0].result()
            try:
                done = event.query()
            except BaseException as exc:
                self._restore_poll_error = exc
                raise
            if not done:
                break
            self._restore_futures.popleft()
            completed.extend(ids)
        return enqueued, completed

    def invalidate_blocks(self, block_ids, request_state_indices):
        owner = getattr(self, "_ascend_recycled_invalidator", None)
        if owner is None or not owner.try_call(self, block_ids, request_state_indices):
            return super().invalidate_blocks(block_ids, request_state_indices)

    def _finish_previous_step(self) -> None:
        super()._finish_previous_step()
        if self.shared_host_region is not None:
            # All ranks must observe TP0's completed local Host writes before reading Source.
            torch.accelerator.current_stream().wait_event(self.host_write_event)
            _core.get_tp_group().broadcast(self._host_write_sync, src=0)

    def shutdown(self):
        context = getattr(self, "_restore_context", None)
        if getattr(self, "_restore_shutdown_done", False):
            if context is not None and context.failed is not None:
                raise context.failed
            if getattr(self, "_restore_poll_error", None) is not None:
                raise self._restore_poll_error
            return
        self._restore_shutdown_started = True
        executor = getattr(self, "_restore_executor", None)
        if executor is not None:
            # Join before draining any stream or freeing mapped Host/KV storage.
            # Queued jobs see the sticky failure and never replay partial work.
            executor.shutdown(wait=True)
            self._restore_executor = None
        submission_error = getattr(self, "_restore_poll_error", None)
        for future in getattr(self, "_restore_futures", ()):
            try:
                future.result()
            except BaseException as exc:
                if submission_error is None:
                    submission_error = exc
        # If any drain fails, retain all owners and do NOT let Core unmap Host
        # storage. A subsequent shutdown may retry the drain, never the transfer.
        stream = getattr(self, "_restore_stream", None)
        if stream is not None:
            stream.synchronize()
        owner = getattr(self, "_page_gather_restore", None)
        if owner is not None:
            owner.close()
        super().shutdown()
        if hasattr(self, "_restore_futures"):
            self._restore_futures.clear()
        self._restore_shutdown_done = True
        if submission_error is not None:
            raise submission_error
