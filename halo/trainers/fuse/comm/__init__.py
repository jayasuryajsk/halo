"""Gradient exchange between data-parallel workers.

Every worker computes full gradients of a layer for its own chunks. Each
gradient *piece* (a slice of an expert stack, or a whole tensor) has one owner
worker; the exchange sums that piece over all workers into an FP32 tensor on
the owner's device. Backends differ only in how bytes cross the PCIe/NVLink
fabric.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

import torch

from ..utils import device_ctx, stream_ctx
from ..weights.fp8 import quantize_rows

GradSet = dict[str, torch.Tensor]


class Exchange(ABC):
    name = ""

    def __init__(self, devices: list[torch.device]) -> None:
        self.devices = devices
        self.n = len(devices)
        self.is_cuda = devices[0].type == "cuda"
        self._streams: dict[tuple[str, int, int], torch.cuda.Stream] = {}

    def stream(self, kind: str, on: int, peer: int) -> torch.cuda.Stream | None:
        if not self.is_cuda:
            return None
        key = (kind, on, peer)
        if key not in self._streams:
            self._streams[key] = torch.cuda.Stream(device=self.devices[on])
        return self._streams[key]

    def synchronize(self, device_index: int) -> None:
        """Block until every exchange stream on ``device_index`` is idle."""
        for (_kind, on, _peer), stream in self._streams.items():
            if on == device_index:
                stream.synchronize()

    @abstractmethod
    def reduce(self, owner: int, name: str, rows: slice | None,
               grads: list[GradSet]) -> torch.Tensor | None:
        """Sum ``grads[k][name][rows]`` over workers into FP32 on ``owner``."""

    def _parts(self, owner: int, name: str, rows: slice | None, grads: list[GradSet]):
        local, remote = None, []
        for k in range(self.n):
            g = grads[k].get(name)
            if g is None:
                continue
            part = g if rows is None else g[rows]
            if k == owner:
                local = part
            else:
                remote.append((k, part))
        return local, remote

    def _pull(self, owner: int, src: int, part: torch.Tensor,
              ready: torch.cuda.Event | None = None) -> torch.Tensor:
        """Copy ``part`` from worker ``src`` to ``owner``; return it ordered on
        the owner's current stream.

        A cross-GPU copy runs on the *source* device's current stream (with an
        event barrier to the destination's), so both ends get dedicated
        streams: otherwise the copy would queue behind whatever the source GPU
        is computing (the next layer's replay, under overlap). The caller
        guarantees ``part`` is complete on the host's view (the engine
        synchronises after each replay); ``ready`` adds an extra event to wait
        for (FP8 codes produced on a quantisation stream).
        """
        device = self.devices[owner]
        if not self.is_cuda:
            return part.to(device)
        main = torch.cuda.current_stream(device)
        if part.device == device:
            # Workers sharing a GPU: no copy, but still order the read.
            if ready is not None:
                main.wait_event(ready)
            part.record_stream(main)
            return part
        send = self.stream("send", src, owner)
        pull = self.stream("pull", owner, src)
        pull.wait_stream(main)  # the buffer is allocated after main's prior work
        if ready is not None:
            send.wait_event(ready)
        with torch.cuda.stream(send), torch.cuda.stream(pull):
            buffer = part.to(device, non_blocking=True)
        part.record_stream(send)
        main.wait_stream(pull)
        buffer.record_stream(main)
        return buffer


class DirectExchange(Exchange):
    """Owner pulls each remote slice in its native dtype (BF16)."""

    name = "direct"

    def reduce(self, owner, name, rows, grads):
        local, remote = self._parts(owner, name, rows, grads)
        if local is None and not remote:
            return None
        device = self.devices[owner]
        with device_ctx(device):
            if not remote:
                assert local is not None
                # Single-worker fast path: avoid zero-init + add_ (3x bandwidth)
                return local.float() if local.dtype != torch.float32 else local.clone()
            shape = (local if local is not None else remote[0][1]).shape
            total = torch.zeros(shape, dtype=torch.float32, device=device)
            for k in range(self.n):
                if local is not None and k == owner:
                    total.add_(local)
                    continue
                for src, part in remote:
                    if src == k:
                        total.add_(self._pull(owner, src, part))
            return total


class FP8Exchange(Exchange):
    """Large remote slices travel as e4m3 codes with one FP32 scale per row.

    Quantisation runs on the source GPU in row blocks so the transient memory
    stays bounded, and halves the bytes on the wire versus BF16. Small or 1-D
    tensors go uncompressed.
    """

    name = "fp8"

    def __init__(self, devices, min_numel: int | None = None, block: int | None = None):
        super().__init__(devices)
        self.min_numel = int(min_numel or os.environ.get("FUSE_FP8_MIN", 1 << 22))
        self.block = int(block or os.environ.get("FUSE_FP8_BLOCK", 1 << 26))

    def _compress(self, part: torch.Tensor) -> bool:
        return part.ndim >= 2 and part.numel() >= self.min_numel and part.is_floating_point()

    def reduce(self, owner, name, rows, grads):
        local, remote = self._parts(owner, name, rows, grads)
        if local is None and not remote:
            return None
        device = self.devices[owner]
        with device_ctx(device):
            shape = (local if local is not None else remote[0][1]).shape
            total = torch.zeros(shape, dtype=torch.float32, device=device)
            if local is not None:
                total.add_(local)
            for src, part in remote:
                if not self._compress(part) or (self.is_cuda and part.device == device):
                    # Small tensors, and workers sharing the owner's GPU, add
                    # the exact gradient: nothing crosses a link. (Logical CPU
                    # workers still compress so tests exercise the lossy path.)
                    total.add_(self._pull(owner, src, part))
                    continue
                width = part.shape[-1]
                flat_total = total.view(-1, width)
                flat_part = part.reshape(-1, width)
                step = max(1, self.block // width)
                consumed = None
                for r0 in range(0, flat_part.shape[0], step):
                    r1 = min(r0 + step, flat_part.shape[0])
                    codes, scale, ready = self._quantize_on_source(src, owner, flat_part[r0:r1],
                                                                   consumed)
                    remote_codes = self._pull(owner, src, codes, ready)
                    remote_scale = self._pull(owner, src, scale, ready)
                    flat_total[r0:r1].add_(remote_codes.float().mul_(remote_scale))
                    consumed = self._mark_consumed(owner)
                    del codes, scale, remote_codes, remote_scale
                if consumed is not None:
                    self.stream("quant", src, owner).wait_event(consumed)
            return total

    def _mark_consumed(self, owner: int) -> torch.cuda.Event | None:
        """Event after the owner has read a block; the source's quantisation
        stream waits on it before reusing that block's memory."""
        if not self.is_cuda:
            return None
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.devices[owner]))
        return event

    def _quantize_on_source(self, src: int, owner: int, rows: torch.Tensor,
                            consumed: torch.cuda.Event | None):
        if not self.is_cuda:
            codes, scale = quantize_rows(rows)
            return codes, scale, None
        device = self.devices[src]
        stream = self.stream("quant", src, owner)
        # No wait on the source's compute stream: the gradients are complete
        # (the engine synchronised after the replay that produced them), and
        # waiting would serialise this with the next layer's replay.
        if consumed is not None:
            # The previous block's codes were allocated on this stream; wait
            # until the owner has read them before the allocator reuses them.
            stream.wait_event(consumed)
        with device_ctx(device), stream_ctx(stream):
            codes, scale = quantize_rows(rows)
            ready = torch.cuda.Event()
            ready.record(stream)
        rows.record_stream(stream)
        return codes, scale, ready


BACKENDS: dict[str, type[Exchange]] = {"direct": DirectExchange, "fp8": FP8Exchange}


def make_exchange(name: str, devices: list[torch.device]) -> Exchange:
    try:
        return BACKENDS[name](devices)
    except KeyError as error:
        raise ValueError(f"unknown exchange {name!r}; choose from {sorted(BACKENDS)}") from error
