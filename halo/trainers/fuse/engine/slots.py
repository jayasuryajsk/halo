"""GPU workspaces ("slots") that layer masters stream into.

Each worker owns two slots so the next layer can copy in while the current
one computes. A slot holds one module per layer *type*; modules of different
types share storage for parameters with equal name, shape and dtype, so a
slot costs roughly one layer of memory however many types the model mixes.

**Single-DMA flat buffer:** When a layer type's streamed tensors occupy a
single contiguous byte span in :class:`~fuse.weights.store.HostStore`, the
slot allocates one flat contiguous ``uint8`` device buffer matching
``HostStore``'s exact byte offsets, so :func:`load_layer` (and D2H writeback)
performs **one single bulk ``copy_(..., non_blocking=True)`` DMA burst per
layer** instead of dozens of per-tensor launches.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn

from ..adapters.base import ModelAdapter
from ..utils import device_ctx, stream_ctx
from ..weights.store import HostStore
from .expert_parallel import find_expert_modules, sharded_rows


def routed_expert_param_names(module: nn.Module) -> set[str]:
    """Full state-dict names of routed MoE expert parameter stacks in ``module``."""
    names: set[str] = set()
    for prefix, (_sub, stacked) in find_expert_modules(module).items():
        for name in stacked:
            names.add(f"{prefix}.{name}" if prefix else name)
    return names


class Slot:
    def __init__(
        self,
        modules: dict[str, nn.Module],
        rows: dict[str, dict[str, slice]] | None = None,
        *,
        flat_buf: torch.Tensor | None = None,
        flat_spans: dict[str, tuple[int, int]] | None = None,
        streamed_keys: dict[str, set[str]] | None = None,
        fp8_scratch: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        self.modules = modules
        #: Per kind: state-dict names holding only this worker's expert rows
        #: (expert parallelism), and which rows of the master they are.
        self.rows = rows or {kind: {} for kind in modules}
        #: Shared flat contiguous byte buffer backing single-DMA views.
        self.flat_buf = flat_buf
        #: Per kind: ``(host_byte_start, host_byte_end)`` in ``HostStore.buffers[i]``
        #: when this kind's streamed tensors map 1:1 into ``flat_buf[:span_len]``.
        self.flat_spans: dict[str, tuple[int, int]] = flat_spans or {}
        #: Per kind: subset of state-dict keys streamed into this slot (all keys if None).
        self.streamed_keys: dict[str, set[str]] = streamed_keys or {}
        #: Scratch GPU buffers for FP8 weight H2D streaming: ``name -> (codes_e4m3, scales_fp32)``.
        self.fp8_scratch: dict[str, tuple[torch.Tensor, torch.Tensor]] = fp8_scratch or {}
        self.ready: torch.cuda.Event | None = None
        self.layer: int | None = None
        self.compiled: dict[str, Any] = {}
        self._views: dict[str, dict[str, torch.Tensor]] = {
            kind: dict(module.state_dict(keep_vars=False)) for kind, module in modules.items()
        }
        # Save original parameter/buffer objects so split-layer pinning can rebind & restore cleanly.
        self._param_slots: dict[str, dict[str, tuple[nn.Module, str, nn.Parameter]]] = {}
        self._buffer_slots: dict[str, dict[str, tuple[nn.Module, str, torch.Tensor]]] = {}
        self._buffers: dict[str, dict[str, tuple[nn.Module, str]]] = {}
        for kind, module in modules.items():
            persistent = set(self._views[kind])
            ptable: dict[str, tuple[nn.Module, str, nn.Parameter]] = {}
            for name, p in module.named_parameters():
                owner_name, _, leaf = name.rpartition(".")
                owner = module.get_submodule(owner_name) if owner_name else module
                ptable[name] = (owner, leaf, p)
            self._param_slots[kind] = ptable

            btable: dict[str, tuple[nn.Module, str, torch.Tensor]] = {}
            non_persistent: dict[str, tuple[nn.Module, str]] = {}
            for name, buf in module.named_buffers():
                owner_name, _, leaf = name.rpartition(".")
                owner = module.get_submodule(owner_name) if owner_name else module
                if name in persistent:
                    btable[name] = (owner, leaf, buf)
                else:
                    non_persistent[name] = (owner, leaf)
            self._buffer_slots[kind] = btable
            self._buffers[kind] = non_persistent

    def views(self, kind: str) -> dict[str, torch.Tensor]:
        return self._views[kind]

    def static_targets(self, kind: str) -> dict[str, tuple[nn.Module, str]]:
        return self._buffers[kind]

    def bind_pinned(
        self,
        kind: str,
        pinned_params: dict[str, nn.Parameter] | None,
        pinned_buffers: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """Zero-copy bind (or restore when ``pinned_params is None``) non-expert tensors."""
        for name, (owner, leaf, orig_p) in self._param_slots[kind].items():
            if pinned_params is not None and name in pinned_params:
                owner._parameters[leaf] = pinned_params[name]
            else:
                owner._parameters[leaf] = orig_p
        for name, (owner, leaf, orig_b) in self._buffer_slots[kind].items():
            if pinned_buffers is not None and name in pinned_buffers:
                owner._buffers[leaf] = pinned_buffers[name]
            else:
                owner._buffers[leaf] = orig_b

    def call_module(self, kind: str) -> Any:
        return self.compiled.get(kind, self.modules[kind])

    def enable_compile(self) -> None:
        torch._dynamo.config.cache_size_limit = max(256, torch._dynamo.config.cache_size_limit)
        torch._dynamo.config.recompile_limit = max(256, getattr(torch._dynamo.config, "recompile_limit", 8))
        for kind, mod in self.modules.items():
            if kind not in self.compiled:
                self.compiled[kind] = torch.compile(mod, dynamic=False)


def _kind_flat_span(
    kind: str,
    indices_for_kind: list[int],
    store: HostStore,
    streamed: set[str],
    rows: dict[str, slice],
) -> tuple[int, int] | None:
    """Return ``(byte_start, byte_end)`` if every layer of ``kind`` in ``store`` shares
    an identical contiguous layout for ``streamed`` with no EP sharding."""
    if rows or not streamed or not indices_for_kind:
        return None
    ref_span: tuple[int, int] | None = None
    ref_rel: dict[str, tuple[int, int, tuple[int, ...], torch.dtype]] | None = None
    for idx in indices_for_kind:
        span = store.contiguous_span(idx, streamed)
        if span is None:
            return None
        layout = store.layer_layouts[idx]
        rel = {k: (layout[k][0] - span[0], layout[k][1], layout[k][2], layout[k][3]) for k in streamed}
        if ref_span is None:
            ref_span = span
            ref_rel = rel
        elif span != ref_span or rel != ref_rel:
            return None
    return ref_span


def build_slot(
    adapter: ModelAdapter,
    store: HostStore,
    representatives: dict[str, int],
    device: torch.device,
    *,
    expert_worker: int | None = None,
    n_workers: int = 1,
    kinds: list[str] | None = None,
    pin_non_expert: bool = False,
    weight_stream: str = "bf16",
) -> Slot:
    """Allocate one slot on ``device`` with a module for every layer type.

    With ``expert_worker`` set (expert parallelism), routed-expert stacks hold
    only that worker's rows of the experts. Non-sharded kinds whose streamed
    tensors are contiguous in ``HostStore`` share one flat GPU byte buffer so
    each layer loads in a single DMA call.
    """
    pool: dict[tuple[str, tuple[int, ...], torch.dtype], nn.Parameter] = {}
    modules: dict[str, nn.Module] = {}
    all_rows: dict[str, dict[str, slice]] = {}
    streamed_by_kind: dict[str, set[str]] = {}
    flat_spans: dict[str, tuple[int, int]] = {}
    templates: dict[str, nn.Module] = {}
    kind_indices: dict[str, list[int]] = {}
    if kinds is not None:
        for i, k in enumerate(kinds):
            if i < len(store.buffers) and store.buffers[i] is not None:
                kind_indices.setdefault(k, []).append(i)
    else:
        for k, idx in representatives.items():
            if idx < len(store.buffers) and store.buffers[idx] is not None:
                kind_indices[k] = [idx]

    # First pass: inspect templates, sharded rows, streamed key sets, and flat spans.
    max_flat_nbytes = 0
    for kind, index in representatives.items():
        template = adapter.new_layer(index)
        templates[kind] = template
        rows = sharded_rows(template, expert_worker, n_workers) if expert_worker is not None else {}
        all_rows[kind] = rows
        all_keys = set(template.state_dict())
        if pin_non_expert:
            exp_keys = routed_expert_param_names(template)
            streamed = exp_keys if exp_keys else all_keys
        else:
            streamed = all_keys
        streamed_by_kind[kind] = streamed
        span = _kind_flat_span(kind, kind_indices.get(kind, []), store, streamed, rows)
        if span is not None:
            flat_spans[kind] = span
            max_flat_nbytes = max(max_flat_nbytes, span[1] - span[0])

    fp8_scratch: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with device_ctx(device):
        flat_buf = (
            torch.empty(max_flat_nbytes, dtype=torch.uint8, device=device)
            if max_flat_nbytes > 0
            else None
        )
        for kind, index in representatives.items():
            template = templates[kind]
            master = store.layers[index]
            rows = all_rows[kind]
            streamed = streamed_by_kind[kind]
            span = flat_spans.get(kind)
            layout = store.layer_layouts[index] if index < len(store.layer_layouts) else {}
            memo: dict[int, Any] = {}
            for name, parameter in template.named_parameters():
                dtype = master[name].dtype
                shape = tuple(parameter.shape)
                if name in rows:
                    shape = (rows[name].stop - rows[name].start, *shape[1:])
                if span is not None and flat_buf is not None and name in streamed and name in layout:
                    off, nbytes, _, _ = layout[name]
                    rel = off - span[0]
                    view = flat_buf[rel : rel + nbytes].view(dtype).view(shape)
                    memo[id(parameter)] = nn.Parameter(view, requires_grad=True)
                else:
                    key = (name, shape, dtype)
                    if key not in pool:
                        pool[key] = nn.Parameter(
                            torch.empty(shape, dtype=dtype, device=device), requires_grad=True
                        )
                    memo[id(parameter)] = pool[key]
                if (
                    weight_stream == "fp8"
                    and name in routed_expert_param_names(template)
                    and name not in fp8_scratch
                    and len(shape) >= 2
                ):
                    fp8_scratch[name] = (
                        torch.empty(shape, dtype=torch.float8_e4m3fn, device=device),
                        torch.empty((*shape[:-1], 1), dtype=torch.float32, device=device),
                    )
            module = copy.deepcopy(template, memo)
            persistent = dict(template.state_dict())
            statics = store.statics[index]
            for name, buffer in list(module.named_buffers()):
                owner_name, _, leaf = name.rpartition(".")
                owner = module.get_submodule(owner_name) if owner_name else module
                if (
                    name in persistent
                    and span is not None
                    and flat_buf is not None
                    and name in streamed
                    and name in layout
                ):
                    off, nbytes, shape, dtype = layout[name]
                    rel = off - span[0]
                    owner._buffers[leaf] = flat_buf[rel : rel + nbytes].view(dtype).view(shape)
                    continue
                if name in persistent:
                    dtype = master[name].dtype
                elif name in statics:
                    dtype = statics[name].dtype
                else:
                    dtype = buffer.dtype
                owner._buffers[leaf] = torch.empty(buffer.shape, dtype=dtype, device=device)
            module.eval()
            modules[kind] = module
    return Slot(
        modules,
        all_rows,
        flat_buf=flat_buf,
        flat_spans=flat_spans,
        streamed_keys=streamed_by_kind,
        fp8_scratch=fp8_scratch,
    )


@torch.no_grad()
def load_layer(
    slot: Slot,
    kind: str,
    index: int,
    store: HostStore,
    stream: torch.cuda.Stream | None,
    device: torch.device,
    *,
    only_keys: set[str] | None = None,
    active_experts: torch.Tensor | None = None,
    expert_keys: set[str] | None = None,
    weight_stream: str = "bf16",
    allow_flat: bool = True,
) -> tuple[int, int]:
    """Copy layer ``index``'s masters into ``slot`` (asynchronously on CUDA).

    Uses a single bulk DMA burst whenever ``slot`` has a matching flat buffer
    span for the requested keys and no sparse/FP8/EP override is active.
    Returns ``(bytes_transferred, dma_copy_calls)``.
    """
    master = store.layers[index]
    statics = store.statics[index]
    non_blocking = store.layer_pinned(index) and device.type == "cuda"
    h2d_bytes = 0
    dma_calls = 0

    rows = slot.rows[kind]
    views = slot.views(kind)
    target_keys = set(views) if only_keys is None else (set(views) & only_keys)
    exp_set = expert_keys or set()
    fp8_layer = store.fp8_shadow.get(index) if weight_stream == "fp8" else None

    use_sparse = active_experts is not None and bool(exp_set & target_keys) and not rows
    use_fp8 = fp8_layer is not None and bool(set(fp8_layer) & target_keys)
    span = slot.flat_spans.get(kind)
    host_buf = store.buffers[index] if index < len(store.buffers) else None
    can_flat = (
        allow_flat
        and span is not None
        and slot.flat_buf is not None
        and host_buf is not None
        and not rows
        and not use_sparse
        and not use_fp8
        and target_keys == slot.streamed_keys.get(kind, set(views))
        and store.contiguous_span(index, target_keys) == span
    )

    with device_ctx(device):
        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream(device))
        with stream_ctx(stream):
            if can_flat:
                assert span is not None and slot.flat_buf is not None and host_buf is not None
                nbytes = span[1] - span[0]
                slot.flat_buf[:nbytes].copy_(
                    host_buf.bytes[span[0] : span[1]], non_blocking=non_blocking
                )
                h2d_bytes += nbytes
                dma_calls += 1
            else:
                active_cpu = (
                    active_experts.to(device="cpu", dtype=torch.long)
                    if active_experts is not None
                    else None
                )
                active_dev = (
                    active_experts.to(device=device, dtype=torch.long)
                    if active_experts is not None
                    else None
                )
                for key, destination in views.items():
                    if key not in target_keys:
                        continue
                    is_exp = key in exp_set
                    if use_fp8 and fp8_layer is not None and key in fp8_layer:
                        codes_h, scale_h = fp8_layer[key]
                        if key in rows:
                            codes_h = codes_h[rows[key]]
                            scale_h = scale_h[rows[key]]
                        if use_sparse and is_exp and active_cpu is not None and active_dev is not None:
                            if active_cpu.numel() == 0:
                                continue
                            c_sub = (
                                codes_h.view(torch.uint8)
                                .index_select(0, active_cpu)
                                .view(torch.float8_e4m3fn)
                                .to(device=device, non_blocking=non_blocking)
                            )
                            s_sub = scale_h.index_select(0, active_cpu).to(
                                device=device, non_blocking=non_blocking
                            )
                            destination.index_copy_(
                                0, active_dev, (c_sub.float() * s_sub).to(destination.dtype)
                            )
                            h2d_bytes += (
                                c_sub.numel() * c_sub.element_size()
                                + s_sub.numel() * s_sub.element_size()
                            )
                            dma_calls += 2
                        else:
                            scratch = slot.fp8_scratch.get(key)
                            if scratch is not None and scratch[0].shape == codes_h.shape:
                                c_dev, s_dev = scratch
                                c_dev.copy_(codes_h, non_blocking=non_blocking)
                                s_dev.copy_(scale_h, non_blocking=non_blocking)
                            else:
                                c_dev = codes_h.to(device=device, non_blocking=non_blocking)
                                s_dev = scale_h.to(device=device, non_blocking=non_blocking)
                            destination.copy_((c_dev.float() * s_dev).to(destination.dtype))
                            h2d_bytes += (
                                codes_h.numel() * codes_h.element_size()
                                + scale_h.numel() * scale_h.element_size()
                            )
                            dma_calls += 2
                        continue

                    source = master[key] if key not in rows else master[key][rows[key]]
                    if use_sparse and is_exp and active_cpu is not None and active_dev is not None:
                        if active_cpu.numel() == 0:
                            continue
                        sub = source.index_select(0, active_cpu)
                        destination.index_copy_(
                            0, active_dev, sub.to(device=device, non_blocking=non_blocking)
                        )
                        h2d_bytes += sub.numel() * sub.element_size()
                        dma_calls += 1
                    else:
                        destination.copy_(source, non_blocking=non_blocking)
                        h2d_bytes += source.numel() * source.element_size()
                        dma_calls += 1

            for name, (owner, leaf) in slot.static_targets(kind).items():
                src_static = statics[name]
                owner._buffers[leaf].copy_(src_static, non_blocking=non_blocking)
                h2d_bytes += src_static.numel() * src_static.element_size()
                dma_calls += 1
            if stream is not None:
                event = torch.cuda.Event()
                event.record(stream)
                slot.ready = event
            else:
                slot.ready = None
    slot.layer = index
    return h2d_bytes, dma_calls


def wait_loaded(slot: Slot, device: torch.device) -> None:
    if slot.ready is not None:
        torch.cuda.current_stream(device).wait_event(slot.ready)
