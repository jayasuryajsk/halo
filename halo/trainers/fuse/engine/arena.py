"""Host buffer for the layer inputs ("anchors") kept between forward and replay."""

from __future__ import annotations

import math

import torch

from ..weights.store import PinnedBuffer


class HostArena:
    """One reusable page-aligned host buffer, page-locked once.

    PyTorch's pinned caching allocator rounds each block up to a power of two
    (a 537 MB capture would take 1 GB); a single registered buffer costs exactly
    its size and is reused every step.
    """

    def __init__(self, pin: bool) -> None:
        self.pin = pin
        self.buffer: PinnedBuffer | None = None
        self.capacity = 0
        self.offset = 0

    @property
    def pinned(self) -> bool:
        return self.buffer is not None and self.buffer.pinned

    def reserve(self, numel: int, dtype: torch.dtype) -> None:
        self.offset = 0
        nbytes = numel * dtype.itemsize
        if self.buffer is not None and self.capacity >= nbytes:
            return
        self.release()
        self.buffer = PinnedBuffer(nbytes, pin=self.pin)
        self.capacity = nbytes

    def take(self, shape: torch.Size, dtype: torch.dtype) -> torch.Tensor:
        nbytes = math.prod(shape) * dtype.itemsize
        offset = -(-self.offset // dtype.itemsize) * dtype.itemsize
        if self.buffer is None or offset + nbytes > self.capacity:
            raise RuntimeError("host arena too small for this step")
        view = self.buffer.view(offset, tuple(shape), dtype)
        self.offset = offset + nbytes
        return view

    def release(self) -> None:
        if self.buffer is not None:
            self.buffer.release()
        self.buffer = None
        self.capacity = 0
        self.offset = 0
