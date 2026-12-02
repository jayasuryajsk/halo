"""Fused Triton kernels for Inkling 2 and Inkling-2-Mini ``BlockAttentionResidual`` and
``MessageAttentionResidual``: fuses block stacking, unweighted fp32 RMSNorm, query dot-products,
block-axis softmax, and weighted sum into SRAM with zero ``[B, S, M, H]`` fp32 allocations."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_BLOCK_H = 1024
_DQ_CHUNKS = 64


@triton.jit
def _block_attn_res_fwd_kernel(
    blocks_ptr,
    partial_ptr,
    queries_ptr,
    out_ptr,
    inv_rms_ptr,
    weights_ptr,
    stride_bt,
    stride_bm,
    stride_bh,
    stride_pt,
    stride_ph,
    stride_qq,
    stride_qh,
    stride_ot,
    stride_oq,
    stride_oh,
    n_tokens,
    k_blocks,
    m_blocks,
    n_queries: tl.constexpr,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    inv_sqrt_h: tl.constexpr,
    block_h: tl.constexpr,
):
    t = tl.program_id(0)
    if t >= n_tokens:
        return

    b_base = blocks_ptr + t * stride_bt
    p_base = partial_ptr + t * stride_pt

    # Pass 1: per block m, compute inv_rms and dot products with every query q.
    for m in range(m_blocks):
        ss = 0.0
        for h0 in range(0, hidden_size, block_h):
            offs = h0 + tl.arange(0, block_h)
            mask = offs < hidden_size
            if m < k_blocks:
                x = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(p_base + offs * stride_ph, mask=mask, other=0.0).to(tl.float32)
            ss += tl.sum(x * x, axis=0)
        inv_rms = 1.0 / tl.sqrt(ss / hidden_size + eps)
        tl.store(inv_rms_ptr + t * m_blocks + m, inv_rms)

        for q in tl.static_range(n_queries):
            q_base = queries_ptr + q * stride_qq
            dot = 0.0
            for h0 in range(0, hidden_size, block_h):
                offs = h0 + tl.arange(0, block_h)
                mask = offs < hidden_size
                if m < k_blocks:
                    x = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(p_base + offs * stride_ph, mask=mask, other=0.0).to(tl.float32)
                qv = tl.load(q_base + offs * stride_qh, mask=mask, other=0.0).to(tl.float32)
                dot += tl.sum(x * qv, axis=0)
            score = dot * inv_rms * inv_sqrt_h
            tl.store(weights_ptr + (t * m_blocks + m) * n_queries + q, score)

    # Softmax over m for each query q (in-place on weights_ptr).
    for q in tl.static_range(n_queries):
        max_s = -1.0e30
        for m in range(m_blocks):
            s = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q)
            max_s = tl.maximum(max_s, s)
        sum_e = 0.0
        for m in range(m_blocks):
            s = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q)
            e = tl.math.exp(s - max_s)
            tl.store(weights_ptr + (t * m_blocks + m) * n_queries + q, e)
            sum_e += e
        inv_sum = 1.0 / sum_e
        for m in range(m_blocks):
            e = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q)
            tl.store(weights_ptr + (t * m_blocks + m) * n_queries + q, e * inv_sum)

    # Pass 2: weighted sum out[t, q, h] = sum_m w[t, m, q] * (x[t, m, h] * inv_rms[t, m]).
    for h0 in range(0, hidden_size, block_h):
        offs = h0 + tl.arange(0, block_h)
        mask = offs < hidden_size
        for q in tl.static_range(n_queries):
            acc = tl.zeros((block_h,), dtype=tl.float32)
            for m in range(m_blocks):
                if m < k_blocks:
                    x = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(p_base + offs * stride_ph, mask=mask, other=0.0).to(tl.float32)
                ir = tl.load(inv_rms_ptr + t * m_blocks + m)
                w = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q)
                acc += (w * ir) * x
            tl.store(out_ptr + t * stride_ot + q * stride_oq + offs * stride_oh, acc, mask=mask)


@triton.jit
def _block_attn_res_bwd_kernel(
    blocks_ptr,
    partial_ptr,
    queries_ptr,
    dout_ptr,
    inv_rms_ptr,
    weights_ptr,
    dblocks_ptr,
    dpartial_ptr,
    ds_ptr,
    stride_bt,
    stride_bm,
    stride_bh,
    stride_pt,
    stride_ph,
    stride_qq,
    stride_qh,
    stride_ot,
    stride_oq,
    stride_oh,
    stride_dbt,
    stride_dbm,
    stride_dbh,
    stride_dpt,
    stride_dph,
    n_tokens,
    k_blocks,
    m_blocks,
    n_queries: tl.constexpr,
    hidden_size: tl.constexpr,
    inv_sqrt_h: tl.constexpr,
    block_h: tl.constexpr,
):
    t = tl.program_id(0)
    if t >= n_tokens:
        return

    b_base = blocks_ptr + t * stride_bt
    p_base = partial_ptr + t * stride_pt
    do_base = dout_ptr + t * stride_ot

    # Step 1: dw[m, q] = sum_h dout[t, q, h] * u[t, m, h], stored temporarily in ds_ptr.
    for m in range(m_blocks):
        ir = tl.load(inv_rms_ptr + t * m_blocks + m)
        for q in tl.static_range(n_queries):
            dot = 0.0
            for h0 in range(0, hidden_size, block_h):
                offs = h0 + tl.arange(0, block_h)
                mask = offs < hidden_size
                if m < k_blocks:
                    x = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(p_base + offs * stride_ph, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(do_base + q * stride_oq + offs * stride_oh, mask=mask, other=0.0).to(tl.float32)
                dot += tl.sum(dy * x, axis=0)
            tl.store(ds_ptr + (t * m_blocks + m) * n_queries + q, dot * ir)

    # Step 2: softmax backward ds[m, q] = w[m, q] * (dw[m, q] - sum_m' w[m', q] * dw[m', q]).
    for q in tl.static_range(n_queries):
        wdw = 0.0
        for m in range(m_blocks):
            w = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q)
            dw = tl.load(ds_ptr + (t * m_blocks + m) * n_queries + q)
            wdw += w * dw
        for m in range(m_blocks):
            w = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q)
            dw = tl.load(ds_ptr + (t * m_blocks + m) * n_queries + q)
            tl.store(ds_ptr + (t * m_blocks + m) * n_queries + q, w * (dw - wdw))

    # Step 3: per block m, compute c_m = (1/H) sum_h du[m, h] * u[m, h], then dx[m, h] = ir * (du - u * c_m).
    for m in range(m_blocks):
        ir = tl.load(inv_rms_ptr + t * m_blocks + m)
        c_acc = 0.0
        for h0 in range(0, hidden_size, block_h):
            offs = h0 + tl.arange(0, block_h)
            mask = offs < hidden_size
            if m < k_blocks:
                u = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=mask, other=0.0).to(tl.float32) * ir
            else:
                u = tl.load(p_base + offs * stride_ph, mask=mask, other=0.0).to(tl.float32) * ir
            du = tl.zeros((block_h,), dtype=tl.float32)
            for q in tl.static_range(n_queries):
                w = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q)
                ds = tl.load(ds_ptr + (t * m_blocks + m) * n_queries + q)
                dy = tl.load(do_base + q * stride_oq + offs * stride_oh, mask=mask, other=0.0).to(tl.float32)
                qv = tl.load(queries_ptr + q * stride_qq + offs * stride_qh, mask=mask, other=0.0).to(tl.float32)
                du += w * dy + (ds * inv_sqrt_h) * qv
            c_acc += tl.sum(du * u, axis=0)
        c_m = c_acc / hidden_size

        for h0 in range(0, hidden_size, block_h):
            offs = h0 + tl.arange(0, block_h)
            mask = offs < hidden_size
            if m < k_blocks:
                u = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=mask, other=0.0).to(tl.float32) * ir
            else:
                u = tl.load(p_base + offs * stride_ph, mask=mask, other=0.0).to(tl.float32) * ir
            du = tl.zeros((block_h,), dtype=tl.float32)
            for q in tl.static_range(n_queries):
                w = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q)
                ds = tl.load(ds_ptr + (t * m_blocks + m) * n_queries + q)
                dy = tl.load(do_base + q * stride_oq + offs * stride_oh, mask=mask, other=0.0).to(tl.float32)
                qv = tl.load(queries_ptr + q * stride_qq + offs * stride_qh, mask=mask, other=0.0).to(tl.float32)
                du += w * dy + (ds * inv_sqrt_h) * qv
            dx = ir * (du - u * c_m)
            if m < k_blocks:
                tl.store(dblocks_ptr + t * stride_dbt + m * stride_dbm + offs * stride_dbh, dx, mask=mask)
            else:
                tl.store(dpartial_ptr + t * stride_dpt + offs * stride_dph, dx, mask=mask)


@triton.jit
def _block_attn_res_bwd_dq_kernel(
    blocks_ptr,
    partial_ptr,
    inv_rms_ptr,
    ds_ptr,
    dq_partial_ptr,
    stride_bt,
    stride_bm,
    stride_bh,
    stride_pt,
    stride_ph,
    n_tokens,
    k_blocks,
    m_blocks,
    n_queries: tl.constexpr,
    hidden_size: tl.constexpr,
    inv_sqrt_h: tl.constexpr,
    n_chunks,
    block_h: tl.constexpr,
):
    chunk_id = tl.program_id(0)
    h_blk = tl.program_id(1)
    offs = h_blk * block_h + tl.arange(0, block_h)
    mask = offs < hidden_size

    chunk_size = (n_tokens + n_chunks - 1) // n_chunks
    t_start = chunk_id * chunk_size
    t_end = tl.minimum(n_tokens, t_start + chunk_size)

    for q in tl.static_range(n_queries):
        acc = tl.zeros((block_h,), dtype=tl.float32)
        for t in range(t_start, t_end):
            for m in range(m_blocks):
                ir = tl.load(inv_rms_ptr + t * m_blocks + m)
                ds = tl.load(ds_ptr + (t * m_blocks + m) * n_queries + q)
                if m < k_blocks:
                    x = tl.load(
                        blocks_ptr + t * stride_bt + m * stride_bm + offs * stride_bh, mask=mask, other=0.0
                    ).to(tl.float32)
                else:
                    x = tl.load(partial_ptr + t * stride_pt + offs * stride_ph, mask=mask, other=0.0).to(tl.float32)
                acc += (ds * ir * inv_sqrt_h) * x
        tl.store(
            dq_partial_ptr + (chunk_id * n_queries + q) * hidden_size + offs,
            acc,
            mask=mask,
        )


@torch.library.custom_op("halo::inkling2_block_attn_res_fwd", mutates_args=())
def _block_attn_res_fwd_op(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Flatten leading batch/seq dims to [T, K, H] and [T, H]; queries is [Q, H] fp32.
    lead_shape = partial_block_states.shape[:-1]
    hidden_size = partial_block_states.shape[-1]
    k_blocks = block_states.shape[-2]
    m_blocks = k_blocks + 1
    n_queries = queries.shape[0]
    n_tokens = math.prod(lead_shape)

    b_flat = block_states.reshape(n_tokens, k_blocks, hidden_size)
    if b_flat.stride(-1) != 1:
        b_flat = b_flat.contiguous()
    p_flat = partial_block_states.reshape(n_tokens, hidden_size)
    if p_flat.stride(-1) != 1:
        p_flat = p_flat.contiguous()
    q_f = queries.float().contiguous()

    out = torch.empty((n_tokens, n_queries, hidden_size), device=b_flat.device, dtype=torch.float32)
    inv_rms = torch.empty((n_tokens, m_blocks), device=b_flat.device, dtype=torch.float32)
    weights = torch.empty((n_tokens, m_blocks, n_queries), device=b_flat.device, dtype=torch.float32)

    if n_tokens > 0:
        _block_attn_res_fwd_kernel[(n_tokens,)](
            b_flat,
            p_flat,
            q_f,
            out,
            inv_rms,
            weights,
            b_flat.stride(0),
            b_flat.stride(1),
            b_flat.stride(2),
            p_flat.stride(0),
            p_flat.stride(1),
            q_f.stride(0),
            q_f.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            n_tokens=n_tokens,
            k_blocks=k_blocks,
            m_blocks=m_blocks,
            n_queries=n_queries,
            hidden_size=hidden_size,
            eps=eps,
            inv_sqrt_h=hidden_size**-0.5,
            block_h=_BLOCK_H,
            num_warps=4,
        )
    return out.view(*lead_shape, n_queries, hidden_size), inv_rms, weights


@_block_attn_res_fwd_op.register_fake
def _block_attn_res_fwd_fake(block_states, partial_block_states, queries, eps):
    lead_shape = partial_block_states.shape[:-1]
    hidden_size = partial_block_states.shape[-1]
    m_blocks = block_states.shape[-2] + 1
    n_queries = queries.shape[0]
    n_tokens = math.prod(lead_shape)
    return (
        torch.empty((*lead_shape, n_queries, hidden_size), device=block_states.device, dtype=torch.float32),
        torch.empty((n_tokens, m_blocks), device=block_states.device, dtype=torch.float32),
        torch.empty((n_tokens, m_blocks, n_queries), device=block_states.device, dtype=torch.float32),
    )


@torch.library.custom_op("halo::inkling2_block_attn_res_bwd", mutates_args=())
def _block_attn_res_bwd_op(
    dout: torch.Tensor,
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    inv_rms: torch.Tensor,
    weights: torch.Tensor,
    need_dq: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lead_shape = partial_block_states.shape[:-1]
    hidden_size = partial_block_states.shape[-1]
    k_blocks = block_states.shape[-2]
    m_blocks = k_blocks + 1
    n_queries = queries.shape[0]
    n_tokens = math.prod(lead_shape)

    b_flat = block_states.reshape(n_tokens, k_blocks, hidden_size)
    if b_flat.stride(-1) != 1:
        b_flat = b_flat.contiguous()
    p_flat = partial_block_states.reshape(n_tokens, hidden_size)
    if p_flat.stride(-1) != 1:
        p_flat = p_flat.contiguous()
    q_f = queries.float().contiguous()
    do_flat = dout.reshape(n_tokens, n_queries, hidden_size).contiguous()

    dblocks = torch.empty((n_tokens, k_blocks, hidden_size), device=b_flat.device, dtype=block_states.dtype)
    dpartial = torch.empty((n_tokens, hidden_size), device=p_flat.device, dtype=partial_block_states.dtype)
    ds = torch.empty((n_tokens, m_blocks, n_queries), device=b_flat.device, dtype=torch.float32)

    if n_tokens > 0:
        _block_attn_res_bwd_kernel[(n_tokens,)](
            b_flat,
            p_flat,
            q_f,
            do_flat,
            inv_rms,
            weights,
            dblocks,
            dpartial,
            ds,
            b_flat.stride(0),
            b_flat.stride(1),
            b_flat.stride(2),
            p_flat.stride(0),
            p_flat.stride(1),
            q_f.stride(0),
            q_f.stride(1),
            do_flat.stride(0),
            do_flat.stride(1),
            do_flat.stride(2),
            dblocks.stride(0),
            dblocks.stride(1),
            dblocks.stride(2),
            dpartial.stride(0),
            dpartial.stride(1),
            n_tokens=n_tokens,
            k_blocks=k_blocks,
            m_blocks=m_blocks,
            n_queries=n_queries,
            hidden_size=hidden_size,
            inv_sqrt_h=hidden_size**-0.5,
            block_h=_BLOCK_H,
            num_warps=4,
        )

    if need_dq and n_tokens > 0:
        n_chunks = min(_DQ_CHUNKS, n_tokens)
        dq_partial = torch.empty((n_chunks, n_queries, hidden_size), device=b_flat.device, dtype=torch.float32)
        grid_dq = (n_chunks, triton.cdiv(hidden_size, _BLOCK_H))
        _block_attn_res_bwd_dq_kernel[grid_dq](
            b_flat,
            p_flat,
            inv_rms,
            ds,
            dq_partial,
            b_flat.stride(0),
            b_flat.stride(1),
            b_flat.stride(2),
            p_flat.stride(0),
            p_flat.stride(1),
            n_tokens=n_tokens,
            k_blocks=k_blocks,
            m_blocks=m_blocks,
            n_queries=n_queries,
            hidden_size=hidden_size,
            inv_sqrt_h=hidden_size**-0.5,
            n_chunks=n_chunks,
            block_h=_BLOCK_H,
            num_warps=4,
        )
        dq = dq_partial.sum(dim=0).to(queries.dtype)
    else:
        dq = torch.zeros_like(queries)

    return dblocks.view(*lead_shape, k_blocks, hidden_size), dpartial.view(*lead_shape, hidden_size), dq


@_block_attn_res_bwd_op.register_fake
def _block_attn_res_bwd_fake(dout, block_states, partial_block_states, queries, inv_rms, weights, need_dq):
    return torch.empty_like(block_states), torch.empty_like(partial_block_states), torch.empty_like(queries)


def _setup_context(ctx, inputs, output):
    block_states, partial_block_states, queries, _eps = inputs
    _out, inv_rms, weights = output
    ctx.save_for_backward(block_states, partial_block_states, queries, inv_rms, weights)
    ctx.need_dq = bool(queries.requires_grad)


def _backward(ctx, grad_out, _grad_ir, _grad_w):
    block_states, partial_block_states, queries, inv_rms, weights = ctx.saved_tensors
    dblocks, dpartial, dq = _block_attn_res_bwd_op(
        grad_out,
        block_states,
        partial_block_states,
        queries,
        inv_rms,
        weights,
        ctx.need_dq,
    )
    return dblocks, dpartial, dq if ctx.need_dq else None, None


_block_attn_res_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def inkling2_block_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Return ``[..., Q, H]`` fp32 weighted block-residual outputs without materializing stacked blocks."""
    out, _, _ = _block_attn_res_fwd_op(block_states, partial_block_states, queries, float(eps))
    return out
