"""Fused Triton MoE gather and weighted-combine kernels for Inkling 2 and Inkling-2-Mini:
replaces ``grouped_mm_experts_forward``'s ``aten::index``, fp32 ``weighted_out`` upcast,
``inv_perm`` unpermute copy, ``sum(dim=1)``, and backward ``index_put_`` scatters with
two zero-atomic, fp32-accumulated kernels (zero ``[T * K, H]`` fp32 allocations)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.inkling2_swiglu import (
    _BLOCK_COLS as _SWIGLU_BLOCK_COLS,
)
from halo.kernels.inkling2_swiglu import (
    _softcapped_swiglu_bwd_kernel,
    _softcapped_swiglu_bwd_with_act_kernel,
    _softcapped_swiglu_fwd_kernel,
)
from halo.kernels.moe_route_sort import fast_moe_route_sort

_BLOCK_H = 1024


@triton.jit
def _moe_gather_fwd_kernel(
    x_ptr,
    perm_ptr,
    out_ptr,
    stride_xt,
    stride_os,
    hidden_size: tl.constexpr,
    top_k: tl.constexpr,
    block_h: tl.constexpr,
):
    s = tl.program_id(0)
    h_blk = tl.program_id(1)
    offs = h_blk * block_h + tl.arange(0, block_h)
    mask = offs < hidden_size

    tok = tl.load(perm_ptr + s) // top_k
    x = tl.load(x_ptr + tok * stride_xt + offs, mask=mask, other=0.0)
    tl.store(out_ptr + s * stride_os + offs, x, mask=mask)


@triton.jit
def _moe_gather_bwd_kernel(
    dout_ptr,
    inv_perm_ptr,
    dx_ptr,
    stride_ds,
    stride_dxt,
    hidden_size: tl.constexpr,
    top_k: tl.constexpr,
    block_h: tl.constexpr,
):
    t = tl.program_id(0)
    h_blk = tl.program_id(1)
    offs = h_blk * block_h + tl.arange(0, block_h)
    mask = offs < hidden_size

    acc = tl.zeros((block_h,), dtype=tl.float32)
    base = t * top_k
    for k in tl.static_range(top_k):
        s = tl.load(inv_perm_ptr + base + k)
        acc += tl.load(dout_ptr + s * stride_ds + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(dx_ptr + t * stride_dxt + offs, acc, mask=mask)


@triton.jit
def _moe_weighted_combine_fwd_kernel(
    proj_ptr,
    weights_ptr,
    inv_perm_ptr,
    out_ptr,
    stride_ps,
    stride_wt,
    stride_wk,
    stride_ot,
    hidden_size: tl.constexpr,
    top_k: tl.constexpr,
    block_h: tl.constexpr,
):
    t = tl.program_id(0)
    h_blk = tl.program_id(1)
    offs = h_blk * block_h + tl.arange(0, block_h)
    mask = offs < hidden_size

    acc = tl.zeros((block_h,), dtype=tl.float32)
    base = t * top_k
    for k in tl.static_range(top_k):
        s = tl.load(inv_perm_ptr + base + k)
        w = tl.load(weights_ptr + t * stride_wt + k * stride_wk).to(tl.float32)
        v = tl.load(proj_ptr + s * stride_ps + offs, mask=mask, other=0.0).to(tl.float32)
        acc += w * v
    tl.store(out_ptr + t * stride_ot + offs, acc, mask=mask)


@triton.jit
def _moe_weighted_combine_bwd_kernel(
    dout_ptr,
    proj_ptr,
    weights_ptr,
    perm_ptr,
    dproj_ptr,
    dweights_ptr,
    stride_dot,
    stride_ps,
    stride_wt,
    stride_wk,
    stride_dps,
    stride_dwt,
    stride_dwk,
    hidden_size: tl.constexpr,
    top_k: tl.constexpr,
    need_dw: tl.constexpr,
    block_h: tl.constexpr,
):
    s = tl.program_id(0)
    flat_idx = tl.load(perm_ptr + s)
    t = flat_idx // top_k
    k = flat_idx % top_k

    w = tl.load(weights_ptr + t * stride_wt + k * stride_wk).to(tl.float32)
    dw_acc = 0.0
    for h0 in range(0, hidden_size, block_h):
        offs = h0 + tl.arange(0, block_h)
        mask = offs < hidden_size
        dy = tl.load(dout_ptr + t * stride_dot + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dproj_ptr + s * stride_dps + offs, dy * w, mask=mask)
        if need_dw:
            p = tl.load(proj_ptr + s * stride_ps + offs, mask=mask, other=0.0).to(tl.float32)
            dw_acc += tl.sum(dy * p, axis=0)

    if need_dw:
        tl.store(dweights_ptr + t * stride_dwt + k * stride_dwk, dw_acc)


class _MoEGatherFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, perm: torch.Tensor, inv_perm: torch.Tensor, top_k: int):
        x = hidden_states if hidden_states.stride(-1) == 1 else hidden_states.contiguous()
        n_tokens, hidden_size = x.shape
        n_slots = perm.shape[0]
        out = torch.empty((n_slots, hidden_size), device=x.device, dtype=x.dtype)
        if n_slots > 0 and hidden_size > 0:
            grid = (n_slots, triton.cdiv(hidden_size, _BLOCK_H))
            _moe_gather_fwd_kernel[grid](
                x,
                perm,
                out,
                x.stride(0),
                out.stride(0),
                hidden_size=hidden_size,
                top_k=top_k,
                block_h=_BLOCK_H,
                num_warps=4,
            )
        ctx.save_for_backward(inv_perm)
        ctx.n_tokens = n_tokens
        ctx.hidden_size = hidden_size
        ctx.top_k = top_k
        ctx.x_dtype = x.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (inv_perm,) = ctx.saved_tensors
        do = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        dx = torch.empty((ctx.n_tokens, ctx.hidden_size), device=do.device, dtype=ctx.x_dtype)
        if ctx.n_tokens > 0 and ctx.hidden_size > 0:
            grid = (ctx.n_tokens, triton.cdiv(ctx.hidden_size, _BLOCK_H))
            _moe_gather_bwd_kernel[grid](
                do,
                inv_perm,
                dx,
                do.stride(0),
                dx.stride(0),
                hidden_size=ctx.hidden_size,
                top_k=ctx.top_k,
                block_h=_BLOCK_H,
                num_warps=4,
            )
        return dx, None, None, None


class _MoEWeightedCombineFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        proj_out: torch.Tensor,
        top_k_weights: torch.Tensor,
        perm: torch.Tensor,
        inv_perm: torch.Tensor,
    ) -> torch.Tensor:
        p = proj_out if proj_out.stride(-1) == 1 else proj_out.contiguous()
        w = top_k_weights.contiguous()
        n_tokens, top_k = w.shape
        hidden_size = p.shape[1]
        out = torch.empty((n_tokens, hidden_size), device=p.device, dtype=p.dtype)
        if n_tokens > 0 and hidden_size > 0:
            grid = (n_tokens, triton.cdiv(hidden_size, _BLOCK_H))
            _moe_weighted_combine_fwd_kernel[grid](
                p,
                w,
                inv_perm,
                out,
                p.stride(0),
                w.stride(0),
                w.stride(1),
                out.stride(0),
                hidden_size=hidden_size,
                top_k=top_k,
                block_h=_BLOCK_H,
                num_warps=4,
            )
        ctx.save_for_backward(p if top_k_weights.requires_grad else None, w, perm)
        ctx.top_k = top_k
        ctx.hidden_size = hidden_size
        ctx.p_dtype = p.dtype
        ctx.w_dtype = top_k_weights.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        p, w, perm = ctx.saved_tensors
        do = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        n_slots = perm.shape[0]
        n_tokens = w.shape[0]
        need_dw = bool(ctx.needs_input_grad[1])

        dproj = torch.empty((n_slots, ctx.hidden_size), device=do.device, dtype=ctx.p_dtype)
        if need_dw:
            dw = torch.empty((n_tokens, ctx.top_k), device=do.device, dtype=torch.float32)
            p_ptr = p
            stride_ps = p.stride(0)
            stride_dwt = dw.stride(0)
            stride_dwk = dw.stride(1)
        else:
            dw = w
            p_ptr = dproj
            stride_ps = dproj.stride(0)
            stride_dwt = 0
            stride_dwk = 0

        if n_slots > 0 and ctx.hidden_size > 0:
            _moe_weighted_combine_bwd_kernel[(n_slots,)](
                do,
                p_ptr,
                w,
                perm,
                dproj,
                dw,
                do.stride(0),
                stride_ps,
                w.stride(0),
                w.stride(1),
                dproj.stride(0),
                stride_dwt,
                stride_dwk,
                hidden_size=ctx.hidden_size,
                top_k=ctx.top_k,
                need_dw=need_dw,
                block_h=_BLOCK_H,
                num_warps=4,
            )
        return dproj, (dw.to(ctx.w_dtype) if need_dw else None), None, None


def _grouped_mm_call(inp: torch.Tensor, weight_t: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    if hasattr(torch.nn.functional, "grouped_mm"):
        return torch.nn.functional.grouped_mm(inp, weight_t, offs=offsets)
    return torch._grouped_mm(inp, weight_t, offs=offsets)


class _FusedFrozenMoEFn(torch.autograd.Function):
    """Single-autograd-node fused MoE for frozen expert weights: eliminates saving ``gathered`` and ``activated``
    (saving 54 MB per 1k tokens per layer pass) and writes SoftcappedSwiGLU backward directly into one contiguous
    ``d_gate_up`` buffer (eliminating ``chunk``'s backward ``torch.cat`` copy)."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        top_k_weights: torch.Tensor,
        top_k_index: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        num_experts: int,
        gate_cap: float,
        up_cap: float,
    ) -> torch.Tensor:
        device = hidden_states.device
        orig_dtype = hidden_states.dtype
        w_dtype = gate_up_proj.dtype
        top_k = top_k_index.shape[-1]
        n_tokens, hidden_size = hidden_states.shape

        with torch.no_grad():
            if top_k_index.is_cuda and num_experts <= 512 and top_k <= 64:
                perm, inv_perm, offsets = fast_moe_route_sort(top_k_index, num_experts)
                n_slots = perm.size(0)
            else:
                expert_ids = top_k_index.reshape(-1).to(torch.int32)
                expert_ids_g, perm = torch.sort(expert_ids)
                n_slots = perm.size(0)
                inv_perm = torch.empty_like(perm)
                inv_perm[perm] = torch.arange(n_slots, device=device, dtype=perm.dtype)
                tokens_per_expert = torch.bincount(expert_ids_g, minlength=num_experts)
                offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

        inp = hidden_states.to(w_dtype) if orig_dtype != w_dtype else hidden_states
        if inp.stride(-1) != 1:
            inp = inp.contiguous()

        gathered = torch.empty((n_slots, hidden_size), device=device, dtype=w_dtype)
        if n_slots > 0 and hidden_size > 0:
            _moe_gather_fwd_kernel[(n_slots, triton.cdiv(hidden_size, _BLOCK_H))](
                inp, perm, gathered, inp.stride(0), gathered.stride(0),
                hidden_size=hidden_size, top_k=top_k, block_h=_BLOCK_H, num_warps=4,
            )

        gate_up = _grouped_mm_call(gathered, gate_up_proj.transpose(-2, -1), offsets)
        del gathered

        inter_size = gate_up.shape[1] // 2
        activated = torch.empty((n_slots, inter_size), device=device, dtype=w_dtype)
        if n_slots > 0 and inter_size > 0:
            g_view = gate_up[:, :inter_size]
            u_view = gate_up[:, inter_size:]
            _softcapped_swiglu_fwd_kernel[(n_slots, triton.cdiv(inter_size, _SWIGLU_BLOCK_COLS))](
                g_view, u_view, activated,
                gate_up.stride(0), gate_up.stride(0), activated.stride(0),
                inter_size,
                gate_cap=gate_cap, up_cap=up_cap,
                inv_gate_cap=1.0 / gate_cap, inv_up_cap=1.0 / up_cap,
                block_cols=_SWIGLU_BLOCK_COLS, num_warps=4,
            )

        proj_out = _grouped_mm_call(activated, down_proj.transpose(-2, -1), offsets)
        del activated

        w = top_k_weights.contiguous()
        out = torch.empty((n_tokens, hidden_size), device=device, dtype=w_dtype)
        if n_tokens > 0 and hidden_size > 0:
            _moe_weighted_combine_fwd_kernel[(n_tokens, triton.cdiv(hidden_size, _BLOCK_H))](
                proj_out, w, inv_perm, out,
                proj_out.stride(0), w.stride(0), w.stride(1), out.stride(0),
                hidden_size=hidden_size, top_k=top_k, block_h=_BLOCK_H, num_warps=4,
            )

        need_dw = top_k_weights.requires_grad
        ctx.save_for_backward(
            gate_up,
            proj_out if need_dw else None,
            w,
            perm,
            inv_perm,
            offsets,
            gate_up_proj,
            down_proj,
        )
        ctx.n_tokens = n_tokens
        ctx.hidden_size = hidden_size
        ctx.inter_size = inter_size
        ctx.top_k = top_k
        ctx.gate_cap = gate_cap
        ctx.up_cap = up_cap
        ctx.orig_dtype = orig_dtype
        ctx.w_dtype = w_dtype
        ctx.weights_dtype = top_k_weights.dtype
        return out if orig_dtype == w_dtype else out.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_up, proj_out, w, perm, inv_perm, offsets, gate_up_proj, down_proj = ctx.saved_tensors
        do = grad_out.to(ctx.w_dtype) if grad_out.dtype != ctx.w_dtype else grad_out
        if do.stride(-1) != 1:
            do = do.contiguous()
        n_slots = perm.shape[0]
        n_tokens = ctx.n_tokens
        hidden_size = ctx.hidden_size
        inter_size = ctx.inter_size
        need_dw = bool(ctx.needs_input_grad[1])

        dproj = torch.empty((n_slots, hidden_size), device=do.device, dtype=ctx.w_dtype)
        if need_dw:
            dw = torch.empty((n_tokens, ctx.top_k), device=do.device, dtype=torch.float32)
            p_ptr, stride_ps, stride_dwt, stride_dwk = proj_out, proj_out.stride(0), dw.stride(0), dw.stride(1)
        else:
            dw, p_ptr, stride_ps, stride_dwt, stride_dwk = w, dproj, dproj.stride(0), 0, 0

        if n_slots > 0 and hidden_size > 0:
            _moe_weighted_combine_bwd_kernel[(n_slots,)](
                do, p_ptr, w, perm, dproj, dw,
                do.stride(0), stride_ps, w.stride(0), w.stride(1),
                dproj.stride(0), stride_dwt, stride_dwk,
                hidden_size=hidden_size, top_k=ctx.top_k, need_dw=need_dw,
                block_h=_BLOCK_H, num_warps=4,
            )

        d_act = _grouped_mm_call(dproj, down_proj, offsets)
        del dproj

        d_gate_up = torch.empty_like(gate_up)
        if n_slots > 0 and inter_size > 0:
            _softcapped_swiglu_bwd_kernel[(n_slots, triton.cdiv(inter_size, _SWIGLU_BLOCK_COLS))](
                d_act,
                gate_up[:, :inter_size],
                gate_up[:, inter_size:],
                d_gate_up[:, :inter_size],
                d_gate_up[:, inter_size:],
                d_act.stride(0),
                gate_up.stride(0),
                gate_up.stride(0),
                d_gate_up.stride(0),
                d_gate_up.stride(0),
                inter_size,
                gate_cap=ctx.gate_cap,
                up_cap=ctx.up_cap,
                inv_gate_cap=1.0 / ctx.gate_cap,
                inv_up_cap=1.0 / ctx.up_cap,
                block_cols=_SWIGLU_BLOCK_COLS,
                num_warps=4,
            )
        del d_act

        d_gathered = _grouped_mm_call(d_gate_up, gate_up_proj, offsets)
        del d_gate_up

        dx = torch.empty((n_tokens, hidden_size), device=do.device, dtype=ctx.w_dtype)
        if n_tokens > 0 and hidden_size > 0:
            _moe_gather_bwd_kernel[(n_tokens, triton.cdiv(hidden_size, _BLOCK_H))](
                d_gathered, inv_perm, dx, d_gathered.stride(0), dx.stride(0),
                hidden_size=hidden_size, top_k=ctx.top_k, block_h=_BLOCK_H, num_warps=4,
            )
        dx_out = dx if ctx.orig_dtype == ctx.w_dtype else dx.to(ctx.orig_dtype)
        dw_out = dw.to(ctx.weights_dtype) if need_dw else None
        return dx_out, dw_out, None, None, None, None, None, None


class _FusedTrainableMoEFn(torch.autograd.Function):
    """Single-autograd-node fused MoE for full-parameter trainable experts.

    Eliminates saving ``gathered`` (302 MB/layer@8k) and ``activated`` (117 MB/layer@8k),
    fuses ``activated`` recomputation into ``_softcapped_swiglu_bwd_with_act_kernel`` at
    zero extra HBM reads, eliminates ``chunk`` backward's ``torch.cat`` copy, and computes
    ``d_gate_up_proj`` and ``d_down_proj`` directly in contiguous ``[E, M, K]`` layout
    (eliminating 46 GB/step of non-contiguous transpose copies before Adafactor).
    """

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        top_k_weights: torch.Tensor,
        top_k_index: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        num_experts: int,
        gate_cap: float,
        up_cap: float,
    ) -> torch.Tensor:
        device = hidden_states.device
        orig_dtype = hidden_states.dtype
        w_dtype = gate_up_proj.dtype
        top_k = top_k_index.shape[-1]
        n_tokens, hidden_size = hidden_states.shape

        with torch.no_grad():
            if top_k_index.is_cuda and num_experts <= 512 and top_k <= 64:
                perm, inv_perm, offsets = fast_moe_route_sort(top_k_index, num_experts)
                n_slots = perm.size(0)
            else:
                expert_ids = top_k_index.reshape(-1).to(torch.int32)
                expert_ids_g, perm = torch.sort(expert_ids)
                n_slots = perm.size(0)
                inv_perm = torch.empty_like(perm)
                inv_perm[perm] = torch.arange(n_slots, device=device, dtype=perm.dtype)
                tokens_per_expert = torch.bincount(expert_ids_g, minlength=num_experts)
                offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

        inp = hidden_states.to(w_dtype) if orig_dtype != w_dtype else hidden_states
        if inp.stride(-1) != 1:
            inp = inp.contiguous()

        gathered = torch.empty((n_slots, hidden_size), device=device, dtype=w_dtype)
        if n_slots > 0 and hidden_size > 0:
            _moe_gather_fwd_kernel[(n_slots, triton.cdiv(hidden_size, _BLOCK_H))](
                inp, perm, gathered, inp.stride(0), gathered.stride(0),
                hidden_size=hidden_size, top_k=top_k, block_h=_BLOCK_H, num_warps=4,
            )

        gate_up = _grouped_mm_call(gathered, gate_up_proj.transpose(-2, -1), offsets)
        del gathered

        inter_size = gate_up.shape[1] // 2
        activated = torch.empty((n_slots, inter_size), device=device, dtype=w_dtype)
        if n_slots > 0 and inter_size > 0:
            _softcapped_swiglu_fwd_kernel[(n_slots, triton.cdiv(inter_size, _SWIGLU_BLOCK_COLS))](
                gate_up[:, :inter_size],
                gate_up[:, inter_size:],
                activated,
                gate_up.stride(0),
                gate_up.stride(0),
                activated.stride(0),
                inter_size,
                gate_cap=gate_cap,
                up_cap=up_cap,
                inv_gate_cap=1.0 / gate_cap,
                inv_up_cap=1.0 / up_cap,
                block_cols=_SWIGLU_BLOCK_COLS,
                num_warps=4,
            )

        proj_out = _grouped_mm_call(activated, down_proj.transpose(-2, -1), offsets)
        del activated

        w = top_k_weights.contiguous()
        out = torch.empty((n_tokens, hidden_size), device=device, dtype=w_dtype)
        if n_tokens > 0 and hidden_size > 0:
            _moe_weighted_combine_fwd_kernel[(n_tokens, triton.cdiv(hidden_size, _BLOCK_H))](
                proj_out, w, inv_perm, out,
                proj_out.stride(0), w.stride(0), w.stride(1), out.stride(0),
                hidden_size=hidden_size, top_k=top_k, block_h=_BLOCK_H, num_warps=4,
            )

        need_dw = top_k_weights.requires_grad
        ctx.save_for_backward(
            inp,
            gate_up,
            proj_out if need_dw else None,
            w,
            perm,
            inv_perm,
            offsets,
            gate_up_proj,
            down_proj,
        )
        ctx.n_tokens = n_tokens
        ctx.hidden_size = hidden_size
        ctx.inter_size = inter_size
        ctx.top_k = top_k
        ctx.gate_cap = gate_cap
        ctx.up_cap = up_cap
        ctx.orig_dtype = orig_dtype
        ctx.w_dtype = w_dtype
        ctx.weights_dtype = top_k_weights.dtype
        return out if orig_dtype == w_dtype else out.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        inp, gate_up, proj_out, w, perm, inv_perm, offsets, gate_up_proj, down_proj = ctx.saved_tensors
        do = grad_out.to(ctx.w_dtype) if grad_out.dtype != ctx.w_dtype else grad_out
        if do.stride(-1) != 1:
            do = do.contiguous()
        n_slots = perm.shape[0]
        n_tokens = ctx.n_tokens
        hidden_size = ctx.hidden_size
        inter_size = ctx.inter_size
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_dgu = bool(ctx.needs_input_grad[3])
        need_ddown = bool(ctx.needs_input_grad[4])

        dproj = torch.empty((n_slots, hidden_size), device=do.device, dtype=ctx.w_dtype)
        if need_dw:
            dw = torch.empty((n_tokens, ctx.top_k), device=do.device, dtype=torch.float32)
            p_ptr, stride_ps, stride_dwt, stride_dwk = proj_out, proj_out.stride(0), dw.stride(0), dw.stride(1)
        else:
            dw, p_ptr, stride_ps, stride_dwt, stride_dwk = w, dproj, dproj.stride(0), 0, 0

        if n_slots > 0 and hidden_size > 0:
            _moe_weighted_combine_bwd_kernel[(n_slots,)](
                do, p_ptr, w, perm, dproj, dw,
                do.stride(0), stride_ps, w.stride(0), w.stride(1),
                dproj.stride(0), stride_dwt, stride_dwk,
                hidden_size=hidden_size, top_k=ctx.top_k, need_dw=need_dw,
                block_h=_BLOCK_H, num_warps=4,
            )

        d_act = _grouped_mm_call(dproj, down_proj, offsets)

        d_gate_up = torch.empty_like(gate_up)
        if need_ddown:
            activated = torch.empty((n_slots, inter_size), device=do.device, dtype=ctx.w_dtype)
            if n_slots > 0 and inter_size > 0:
                _softcapped_swiglu_bwd_with_act_kernel[(n_slots, triton.cdiv(inter_size, _SWIGLU_BLOCK_COLS))](
                    d_act,
                    gate_up[:, :inter_size],
                    gate_up[:, inter_size:],
                    d_gate_up[:, :inter_size],
                    d_gate_up[:, inter_size:],
                    activated,
                    d_act.stride(0),
                    gate_up.stride(0),
                    gate_up.stride(0),
                    d_gate_up.stride(0),
                    d_gate_up.stride(0),
                    activated.stride(0),
                    inter_size,
                    gate_cap=ctx.gate_cap,
                    up_cap=ctx.up_cap,
                    inv_gate_cap=1.0 / ctx.gate_cap,
                    inv_up_cap=1.0 / ctx.up_cap,
                    block_cols=_SWIGLU_BLOCK_COLS,
                    num_warps=4,
                )
            d_down_proj = (
                _grouped_mm_call(dproj.transpose(-2, -1), activated, offsets)
                if n_slots > 0
                else torch.zeros_like(down_proj)
            )
            del activated
        else:
            if n_slots > 0 and inter_size > 0:
                _softcapped_swiglu_bwd_kernel[(n_slots, triton.cdiv(inter_size, _SWIGLU_BLOCK_COLS))](
                    d_act,
                    gate_up[:, :inter_size],
                    gate_up[:, inter_size:],
                    d_gate_up[:, :inter_size],
                    d_gate_up[:, inter_size:],
                    d_act.stride(0),
                    gate_up.stride(0),
                    gate_up.stride(0),
                    d_gate_up.stride(0),
                    d_gate_up.stride(0),
                    inter_size,
                    gate_cap=ctx.gate_cap,
                    up_cap=ctx.up_cap,
                    inv_gate_cap=1.0 / ctx.gate_cap,
                    inv_up_cap=1.0 / ctx.up_cap,
                    block_cols=_SWIGLU_BLOCK_COLS,
                    num_warps=4,
                )
            d_down_proj = None
        del dproj, d_act

        if need_dgu:
            gathered = torch.empty((n_slots, hidden_size), device=do.device, dtype=ctx.w_dtype)
            if n_slots > 0 and hidden_size > 0:
                _moe_gather_fwd_kernel[(n_slots, triton.cdiv(hidden_size, _BLOCK_H))](
                    inp, perm, gathered, inp.stride(0), gathered.stride(0),
                    hidden_size=hidden_size, top_k=ctx.top_k, block_h=_BLOCK_H, num_warps=4,
                )
            d_gate_up_proj = (
                _grouped_mm_call(d_gate_up.transpose(-2, -1), gathered, offsets)
                if n_slots > 0
                else torch.zeros_like(gate_up_proj)
            )
            del gathered
        else:
            d_gate_up_proj = None

        if need_dx:
            d_gathered = _grouped_mm_call(d_gate_up, gate_up_proj, offsets)
            dx = torch.empty((n_tokens, hidden_size), device=do.device, dtype=ctx.w_dtype)
            if n_tokens > 0 and hidden_size > 0:
                _moe_gather_bwd_kernel[(n_tokens, triton.cdiv(hidden_size, _BLOCK_H))](
                    d_gathered, inv_perm, dx, d_gathered.stride(0), dx.stride(0),
                    hidden_size=hidden_size, top_k=ctx.top_k, block_h=_BLOCK_H, num_warps=4,
                )
            del d_gathered
            dx_out = dx if ctx.orig_dtype == ctx.w_dtype else dx.to(ctx.orig_dtype)
        else:
            dx_out = None
        del d_gate_up

        dw_out = dw.to(ctx.weights_dtype) if need_dw else None
        return dx_out, dw_out, None, d_gate_up_proj, d_down_proj, None, None, None


def inkling2_grouped_moe_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    apply_gate,
    num_experts: int,
    *,
    gate_cap: float | None = None,
    up_cap: float | None = None,
) -> torch.Tensor:
    """Fused-gather + grouped_mm + SoftcappedSwiGLU + grouped_mm + fused-weighted-combine.
    Uses single-node zero-saved-intermediate fast paths for both frozen and trainable experts."""
    if gate_cap is not None and up_cap is not None:
        fn_cls = (
            _FusedFrozenMoEFn
            if (not gate_up_proj.requires_grad and not down_proj.requires_grad)
            else _FusedTrainableMoEFn
        )
        return fn_cls.apply(
            hidden_states,
            top_k_weights,
            top_k_index,
            gate_up_proj,
            down_proj,
            num_experts,
            float(gate_cap),
            float(up_cap),
        )

    device = hidden_states.device
    top_k = top_k_index.shape[-1]
    expert_ids = top_k_index.reshape(-1).to(torch.int32)

    with torch.no_grad():
        expert_ids_g, perm = torch.sort(expert_ids)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.size(0), device=device, dtype=perm.dtype)
        tokens_per_expert = torch.bincount(expert_ids_g, minlength=num_experts)
        offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

    inp = hidden_states.to(gate_up_proj.dtype) if hidden_states.dtype != gate_up_proj.dtype else hidden_states
    gathered = _MoEGatherFn.apply(inp, perm, inv_perm, top_k)
    gate_up = _grouped_mm_call(gathered, gate_up_proj.transpose(-2, -1), offsets)
    activated = apply_gate(gate_up)
    proj_out = _grouped_mm_call(activated, down_proj.transpose(-2, -1), offsets)
    out = _MoEWeightedCombineFn.apply(proj_out, top_k_weights, perm, inv_perm)
    return out if out.dtype == hidden_states.dtype else out.to(hidden_states.dtype)
