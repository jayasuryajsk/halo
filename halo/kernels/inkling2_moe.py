"""Fused Triton MoE gather and weighted-combine kernels for Inkling 2 and Inkling-2-Mini:
replaces ``grouped_mm_experts_forward``'s ``aten::index``, fp32 ``weighted_out`` upcast,
``inv_perm`` unpermute copy, ``sum(dim=1)``, and backward ``index_put_`` scatters with
two zero-atomic, fp32-accumulated kernels (zero ``[T * K, H]`` fp32 allocations)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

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


def inkling2_grouped_moe_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    apply_gate,
    num_experts: int,
) -> torch.Tensor:
    """Fused-gather + grouped_mm + SoftcappedSwiGLU + grouped_mm + fused-weighted-combine."""
    device = hidden_states.device
    top_k = top_k_index.shape[-1]
    expert_ids = top_k_index.reshape(-1)

    with torch.no_grad():
        expert_ids_g, perm = torch.sort(expert_ids)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.size(0), device=device, dtype=perm.dtype)
        tokens_per_expert = torch.histc(expert_ids_g.int(), bins=num_experts, min=0, max=num_experts - 1)
        offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

    inp = hidden_states.to(gate_up_proj.dtype) if hidden_states.dtype != gate_up_proj.dtype else hidden_states
    gathered = _MoEGatherFn.apply(inp, perm, inv_perm, top_k)
    gate_up = _grouped_mm_call(gathered, gate_up_proj.transpose(-2, -1), offsets)
    activated = apply_gate(gate_up)
    proj_out = _grouped_mm_call(activated, down_proj.transpose(-2, -1), offsets)
    out = _MoEWeightedCombineFn.apply(proj_out, top_k_weights, perm, inv_perm)
    return out if out.dtype == hidden_states.dtype else out.to(hidden_states.dtype)
