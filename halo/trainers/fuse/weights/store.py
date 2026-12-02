"""Host-resident master weights.

The decoder's only full copy lives here, one dict of tensors per layer, keyed
exactly like the layer's ``state_dict``. GPUs hold nothing but the one or two
layers currently streaming through them.

Each layer's tensors are views into one page-aligned host buffer. That keeps a
layer contiguous in RAM and lets it be page-locked with a single
``cudaHostRegister`` call: registering many small tensors separately fails as
soon as two of them share a 4 KiB page, and PyTorch's pinned allocator would
round every tensor up to a power of two.
"""

from __future__ import annotations

import ctypes
import gc
import warnings
import weakref
from collections.abc import Callable
from typing import Any

import torch

from ..adapters.base import ModelAdapter
from .fp8 import dequantize_blockwise, is_fp8, leading_slices, quantize_rows, scale_name_for

PAGE = 4096
_ALIGN = 64


def _code(value: Any) -> int:
    return int(getattr(value, "value", value))


def _clear_cuda_error() -> None:
    """Reset the runtime's last-error state after a failed runtime call.

    Otherwise the next unrelated CUDA call in PyTorch reports it. Older torch
    builds do not expose ``cudaGetLastError`` through ``torch.cuda.cudart()``,
    so fall back to the loaded libcudart.
    """
    fn = getattr(torch.cuda.cudart(), "cudaGetLastError", None)
    if fn is not None:
        fn()
        return
    try:
        with open("/proc/self/maps") as maps:
            paths = {line.split()[-1] for line in maps if "libcudart.so" in line}
        for path in paths:
            ctypes.CDLL(path).cudaGetLastError()
    except OSError:
        pass


def _unregister(raw: torch.Tensor, ptr: int) -> None:
    # ``raw`` is held here only so the memory outlives its registration: if the
    # allocation were freed first, the next allocation at the same address would
    # fail to register ("already mapped").
    if torch.cuda.is_available():
        if _code(torch.cuda.cudart().cudaHostUnregister(ptr)) != 0:
            _clear_cuda_error()


class PinnedBuffer:
    """A page-aligned host byte buffer, optionally page-locked for async DMA.

    The registration is undone when the buffer is released or garbage
    collected, whichever comes first.
    """

    def __init__(self, nbytes: int, pin: bool) -> None:
        rounded = max(PAGE, -(-nbytes // PAGE) * PAGE)
        raw = torch.empty(rounded + PAGE, dtype=torch.uint8)
        start = (-raw.data_ptr()) % PAGE
        self.bytes = raw[start:start + rounded]
        self.pinned = False
        self._finalizer: weakref.finalize | None = None
        if pin and torch.cuda.is_available():
            ptr = self.bytes.data_ptr()
            code = _code(torch.cuda.cudart().cudaHostRegister(ptr, rounded, 0))
            if code == 0:
                self.pinned = True
                self._finalizer = weakref.finalize(self, _unregister, raw, ptr)
            else:
                _clear_cuda_error()
                warnings.warn(f"cudaHostRegister failed (error {code}); host->GPU copies of "
                              "this buffer will be synchronous", stacklevel=2)

    def view(self, offset: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        nbytes = _numel(shape) * dtype.itemsize
        return self.bytes[offset:offset + nbytes].view(dtype).view(shape)

    def release(self) -> None:
        if self._finalizer is not None:
            self._finalizer()
            self._finalizer = None
        self.pinned = False


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for size in shape:
        n *= size
    return n


class HostStore:
    """Per-layer master tensors in host RAM plus the small per-layer statics."""

    def __init__(
        self,
        layers: list[dict[str, torch.Tensor]],
        statics: list[dict[str, torch.Tensor]],
        buffers: list[PinnedBuffer | None] | None = None,
        layer_nbytes: list[int] | None = None,
        layer_layouts: list[dict[str, tuple[int, int, tuple[int, ...], torch.dtype]]] | None = None,
    ) -> None:
        self.layers = layers
        #: Non-persistent buffers (not in state_dict) the workspace still needs.
        self.statics = statics
        self.buffers: list[PinnedBuffer | None] = buffers or []
        #: Exact used byte length in ``self.buffers[i]`` for each layer (0 if GPU-resident).
        self.layer_nbytes: list[int] = layer_nbytes or [0] * len(layers)
        #: Per-layer mapping ``key -> (byte_offset, byte_len, shape, dtype)`` inside ``buffers[i]``.
        self.layer_layouts: list[dict[str, tuple[int, int, tuple[int, ...], torch.dtype]]] = (
            layer_layouts or [{} for _ in layers]
        )
        #: Optional host-RAM FP8 shadow ``layer_idx -> name -> (codes_e4m3, scales_fp32)``.
        self.fp8_shadow: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}

    def __len__(self) -> int:
        return len(self.layers)

    @property
    def pinned(self) -> bool:
        """True when every host-resident layer is page-locked (async copies are safe to issue)."""
        host_bufs = [b for b in self.buffers if b is not None]
        return bool(host_bufs) and all(buffer.pinned for buffer in host_bufs)

    def layer_pinned(self, index: int) -> bool:
        return bool(self.buffers) and self.buffers[index] is not None and self.buffers[index].pinned

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for layer in self.layers for t in layer.values())

    def fp8_shadow_nbytes(self) -> int:
        return sum(
            codes.numel() * codes.element_size() + scale.numel() * scale.element_size()
            for layer_map in self.fp8_shadow.values()
            for codes, scale in layer_map.values()
        )

    @torch.no_grad()
    def build_fp8_shadow(
        self,
        layer_idx: int,
        names: set[str],
        *,
        pin: bool = False,
        device: torch.device | None = None,
    ) -> None:
        """Build a host-RAM per-row e4m3 FP8 shadow copy for selected tensors of ``layer_idx``."""
        master = self.layers[layer_idx]
        layer_map = self.fp8_shadow.setdefault(layer_idx, {})
        use_pin = pin and torch.cuda.is_available()
        use_dev = device if (device is not None and device.type == "cuda") else None
        for name in sorted(names):
            tensor = master.get(name)
            if tensor is None or not tensor.is_floating_point() or tensor.ndim < 2:
                continue
            src = tensor.detach().to(use_dev) if use_dev is not None else tensor.detach().cpu()
            codes, scale = quantize_rows(src)
            codes = codes.to("cpu").contiguous()
            scale = scale.to("cpu").contiguous()
            if use_pin:
                codes = codes.pin_memory()
                scale = scale.pin_memory()
            layer_map[name] = (codes, scale)

    @torch.no_grad()
    def update_fp8_shadow_from_device(
        self,
        layer_idx: int,
        name: str,
        updated_device_tensor: torch.Tensor,
        *,
        rows: slice | None = None,
        active_indices: torch.Tensor | None = None,
        non_blocking: bool = False,
    ) -> None:
        """Quantize an already-updated GPU tensor in place and copy the FP8 shadow back to host."""
        layer_map = self.fp8_shadow.get(layer_idx)
        if not layer_map or name not in layer_map:
            return
        codes, scale = layer_map[name]
        if active_indices is not None:
            idx_dev = active_indices.to(device=updated_device_tensor.device, dtype=torch.long)
            if idx_dev.numel() == 0:
                return
            src = updated_device_tensor.index_select(0, idx_dev)
            new_c, new_s = quantize_rows(src)
            idx_cpu = active_indices.to(device="cpu", dtype=torch.long)
            if rows is not None:
                idx_cpu = idx_cpu + rows.start
            codes.view(torch.uint8).index_copy_(
                0, idx_cpu, new_c.view(torch.uint8).to("cpu", non_blocking=non_blocking)
            )
            scale.index_copy_(0, idx_cpu, new_s.to("cpu", non_blocking=non_blocking))
            return
        new_c, new_s = quantize_rows(updated_device_tensor)
        if rows is not None:
            codes[rows].copy_(new_c, non_blocking=non_blocking)
            scale[rows].copy_(new_s, non_blocking=non_blocking)
        else:
            codes.copy_(new_c, non_blocking=non_blocking)
            scale.copy_(new_s, non_blocking=non_blocking)

    @torch.no_grad()
    def refresh_fp8_shadow(
        self,
        layer_idx: int,
        name: str,
        *,
        rows: slice | None = None,
        active_indices: torch.Tensor | None = None,
    ) -> None:
        """Re-quantize updated rows of ``name`` in ``layer_idx`` into ``self.fp8_shadow``."""
        layer_map = self.fp8_shadow.get(layer_idx)
        if not layer_map or name not in layer_map:
            return
        codes, scale = layer_map[name]
        master = self.layers[layer_idx][name]
        if active_indices is not None:
            idx = active_indices.to(device="cpu", dtype=torch.long)
            if idx.numel() == 0:
                return
            src = master.detach().cpu().index_select(0, idx)
            new_c, new_s = quantize_rows(src)
            codes.view(torch.uint8).index_copy_(0, idx, new_c.view(torch.uint8))
            scale.index_copy_(0, idx, new_s)
            return
        if rows is not None:
            src = master[rows].detach().cpu()
            new_c, new_s = quantize_rows(src)
            codes[rows].copy_(new_c)
            scale[rows].copy_(new_s)
            return
        new_c, new_s = quantize_rows(master.detach().cpu())
        codes.copy_(new_c)
        scale.copy_(new_s)

    def contiguous_span(self, index: int, keys: list[str] | set[str]) -> tuple[int, int] | None:
        """Return ``(byte_start, byte_end)`` if ``keys`` occupy one contiguous aligned span
        in ``self.buffers[index]``, else ``None``."""
        if not keys or index >= len(self.buffers) or self.buffers[index] is None:
            return None
        layout = self.layer_layouts[index]
        if not layout or any(k not in layout for k in keys):
            return None
        items = sorted((layout[k][0], layout[k][1], k) for k in keys)
        # Check that no other tensor in this layer sits between min_off and max_end.
        span_start = items[0][0]
        last_off, last_len, _ = items[-1]
        span_end = last_off + last_len
        selected = set(keys)
        for other_k, (off, nbytes, _, _) in layout.items():
            if other_k in selected:
                continue
            if off < span_end and (off + nbytes) > span_start:
                return None
        return span_start, span_end

    @classmethod
    def build(cls, adapter: ModelAdapter, *, master_dtype: torch.dtype | None = torch.bfloat16,
              pin: bool = False, free_source: bool = True,
              gpu_resident_layers: set[int] | None = None,
              gpu_device: torch.device | None = None,
              log: Callable[..., Any] | None = None) -> HostStore:
        """Copy every decoder layer of ``adapter.model`` into host (or GPU-resident) masters.

        FP8 blockwise tensors are dequantised. Floating tensors become
        ``master_dtype`` except those the checkpoint keeps in FP32 (router
        biases, decay parameters), which stay FP32. Layers listed in
        ``gpu_resident_layers`` are placed directly on ``gpu_device`` with zero
        host RAM allocation (letting 26B+ models fit across GPU VRAM + modest host RAM).
        With ``free_source`` each source layer is moved to the meta device once copied,
        so peak memory stays near one copy of the model.
        """
        layers: list[dict[str, torch.Tensor]] = []
        statics: list[dict[str, torch.Tensor]] = []
        buffers: list[PinnedBuffer | None] = []
        layer_nbytes: list[int] = []
        layer_layouts: list[dict[str, tuple[int, int, tuple[int, ...], torch.dtype]]] = []
        gpu_set = set(gpu_resident_layers or ())
        if gpu_set and gpu_device is None:
            gpu_device = torch.device("cuda:0")
        n = adapter.num_layers()
        for index in range(n):
            source = adapter.layers[index]
            template = adapter.new_layer(index)
            source_state = source.state_dict()
            keys = list(template.state_dict())
            missing = [key for key in keys if key not in source_state]
            if missing:
                raise KeyError(f"layer {index}: {missing[0]} missing from the source model")
            on_gpu = index in gpu_set
            master: dict[str, torch.Tensor] = {}
            buffer: PinnedBuffer | None = None
            layout_map: dict[str, tuple[int, int, tuple[int, ...], torch.dtype]] = {}
            offset = 0
            if on_gpu:
                assert gpu_device is not None
                with torch.no_grad():
                    for key in keys:
                        shape = tuple(source_state[key].shape)
                        dtype = _master_dtype(source_state[key], master_dtype)
                        view = torch.empty(shape, dtype=dtype, device=gpu_device)
                        _fill(view, key, source_state)
                        master[key] = view
                        offset += _numel(shape) * dtype.itemsize
            else:
                layout: list[tuple[str, tuple[int, ...], torch.dtype, int]] = []
                for key in keys:
                    shape = tuple(source_state[key].shape)
                    dtype = _master_dtype(source_state[key], master_dtype)
                    nbytes = _numel(shape) * dtype.itemsize
                    layout.append((key, shape, dtype, offset))
                    layout_map[key] = (offset, nbytes, shape, dtype)
                    offset += -(-nbytes // _ALIGN) * _ALIGN
                buffer = PinnedBuffer(offset, pin=pin)
                with torch.no_grad():
                    for key, shape, dtype, at in layout:
                        view = buffer.view(at, shape, dtype)
                        _fill(view, key, source_state)
                        master[key] = view
            with torch.no_grad():
                persistent = set(keys)
                source_buffers = dict(source.named_buffers())
                layer_statics = {}
                for name, _ in template.named_buffers():
                    if name in persistent:
                        continue
                    if name not in source_buffers:
                        raise KeyError(f"layer {index}: buffer {name} missing from the source model")
                    layer_statics[name] = source_buffers[name].detach().to("cpu", copy=True)
            layers.append(master)
            statics.append(layer_statics)
            buffers.append(buffer)
            layer_nbytes.append(0 if on_gpu else offset)
            layer_layouts.append(layout_map)
            del source_state, template
            if free_source:
                source.to("meta")
                gc.collect()
            if log is not None:
                log("master_built", layer=index, of=n, gib=round(offset / 2**30, 3),
                    pinned=(buffer.pinned if buffer is not None else False), gpu_resident=on_gpu)
        return cls(layers, statics, buffers, layer_nbytes, layer_layouts)

    def clone(self, *, pin: bool = False) -> HostStore:
        """Create an independent host-RAM copy of all layer masters and statics.

        Always places the cloned masters in host RAM (even if any source layer
        lives on GPU), so a frozen reference snapshot never consumes GPU VRAM.
        """
        layers: list[dict[str, torch.Tensor]] = []
        statics: list[dict[str, torch.Tensor]] = []
        buffers: list[PinnedBuffer | None] = []
        layer_nbytes: list[int] = []
        layer_layouts: list[dict[str, tuple[int, int, tuple[int, ...], torch.dtype]]] = []
        with torch.no_grad():
            for master, layer_statics in zip(self.layers, self.statics, strict=True):
                layout: list[tuple[str, tuple[int, ...], torch.dtype, int]] = []
                layout_map: dict[str, tuple[int, int, tuple[int, ...], torch.dtype]] = {}
                offset = 0
                for key, tensor in master.items():
                    shape = tuple(tensor.shape)
                    dtype = tensor.dtype
                    nbytes = _numel(shape) * dtype.itemsize
                    layout.append((key, shape, dtype, offset))
                    layout_map[key] = (offset, nbytes, shape, dtype)
                    offset += -(-nbytes // _ALIGN) * _ALIGN
                buffer = PinnedBuffer(offset, pin=pin)
                cloned: dict[str, torch.Tensor] = {}
                for key, shape, dtype, at in layout:
                    view = buffer.view(at, shape, dtype)
                    view.copy_(master[key].detach().to("cpu"))
                    cloned[key] = view
                layers.append(cloned)
                statics.append({k: v.detach().to("cpu", copy=True) for k, v in layer_statics.items()})
                buffers.append(buffer)
                layer_nbytes.append(offset)
                layer_layouts.append(layout_map)
        return HostStore(layers, statics, buffers, layer_nbytes, layer_layouts)

    def release(self) -> None:
        for buffer in self.buffers:
            if buffer is not None:
                buffer.release()
        self.layers, self.statics, self.buffers = [], [], []
        self.layer_nbytes, self.layer_layouts = [], []
        self.fp8_shadow.clear()


def _master_dtype(value: torch.Tensor, dtype: torch.dtype | None) -> torch.dtype:
    if is_fp8(value):
        return dtype or torch.bfloat16
    if not value.is_floating_point() or dtype is None or value.dtype == torch.float32:
        return value.dtype
    return dtype


def _fill(out: torch.Tensor, key: str, state: dict[str, torch.Tensor]) -> None:
    value = state[key]
    if is_fp8(value):
        scale_key = scale_name_for(key, state)
        if scale_key is None:
            raise KeyError(f"FP8 tensor {key} has no inverse scale")
        scale = state[scale_key]
        for rows in leading_slices(value):
            out[rows].copy_(dequantize_blockwise(value[rows], scale[rows], out.dtype).cpu())
        return
    out.copy_(value.detach())
