"""Fused Triton kernels for Inkling 2 and Inkling-2-Mini ``BlockAttentionResidual`` and
``MessageAttentionResidual``: fuses block stacking, unweighted fp32 RMSNorm, query dot-products,
block-axis softmax, and weighted sum into SRAM with zero ``[B, S, M, H]`` fp32 allocations."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_BLOCK_H_1Q = 1024
_BLOCK_H_MQ = 512
_DQ_CHUNKS = 256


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
    q_pad: tl.constexpr,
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

    if n_queries == 1:
        # Single-pass 1-query path: load x once per block m for both ss and dot(x, q0).
        for m in range(m_blocks):
            ss = 0.0
            dot = 0.0
            for h0 in range(0, hidden_size, block_h):
                offs = h0 + tl.arange(0, block_h)
                mask = offs < hidden_size
                if m < k_blocks:
                    x = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(p_base + offs * stride_ph, mask=mask, other=0.0).to(tl.float32)
                qv = tl.load(queries_ptr + offs * stride_qh, mask=mask, other=0.0).to(tl.float32)
                ss += tl.sum(x * x, axis=0)
                dot += tl.sum(x * qv, axis=0)
            inv_rms = 1.0 / tl.sqrt(ss / hidden_size + eps)
            tl.store(inv_rms_ptr + t * m_blocks + m, inv_rms)
            tl.store(weights_ptr + t * m_blocks + m, dot * inv_rms * inv_sqrt_h)
        tl.debug_barrier()

        max_s = -1.0e30
        for m in range(m_blocks):
            s = tl.load(weights_ptr + t * m_blocks + m)
            max_s = tl.maximum(max_s, s)
        sum_e = 0.0
        for m in range(m_blocks):
            s = tl.load(weights_ptr + t * m_blocks + m)
            e = tl.math.exp(s - max_s)
            tl.store(weights_ptr + t * m_blocks + m, e)
            sum_e += e
        tl.debug_barrier()
        inv_sum = 1.0 / sum_e
        for m in range(m_blocks):
            e = tl.load(weights_ptr + t * m_blocks + m)
            tl.store(weights_ptr + t * m_blocks + m, e * inv_sum)
        tl.debug_barrier()

        for h0 in range(0, hidden_size, block_h):
            offs = h0 + tl.arange(0, block_h)
            mask = offs < hidden_size
            acc = tl.zeros((block_h,), dtype=tl.float32)
            for m in range(m_blocks):
                if m < k_blocks:
                    x = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(p_base + offs * stride_ph, mask=mask, other=0.0).to(tl.float32)
                ir = tl.load(inv_rms_ptr + t * m_blocks + m)
                w = tl.load(weights_ptr + t * m_blocks + m)
                acc += (w * ir) * x
            tl.store(out_ptr + t * stride_ot + offs * stride_oh, acc, mask=mask)
    else:
        # Single-pass multi-query path: load each x once per block m for ss and all Q queries.
        q_offs = tl.arange(0, q_pad)
        q_mask = q_offs < n_queries

        for m in range(m_blocks):
            ss = 0.0
            dots = tl.zeros((q_pad,), dtype=tl.float32)
            for h0 in range(0, hidden_size, block_h):
                offs = h0 + tl.arange(0, block_h)
                h_mask = offs < hidden_size
                if m < k_blocks:
                    x = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=h_mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(p_base + offs * stride_ph, mask=h_mask, other=0.0).to(tl.float32)
                qv = tl.load(
                    queries_ptr + q_offs[:, None] * stride_qq + offs[None, :] * stride_qh,
                    mask=q_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                ss += tl.sum(x * x, axis=0)
                dots += tl.sum(qv * x[None, :], axis=1)
            inv_rms = 1.0 / tl.sqrt(ss / hidden_size + eps)
            tl.store(inv_rms_ptr + t * m_blocks + m, inv_rms)
            tl.store(weights_ptr + (t * m_blocks + m) * n_queries + q_offs, dots * inv_rms * inv_sqrt_h, mask=q_mask)
        tl.debug_barrier()

        # Vectorized softmax over m for all queries simultaneously.
        max_s = tl.full((q_pad,), -1.0e30, dtype=tl.float32)
        for m in range(m_blocks):
            s = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q_offs, mask=q_mask, other=-1.0e30)
            max_s = tl.maximum(max_s, s)
        sum_e = tl.zeros((q_pad,), dtype=tl.float32)
        for m in range(m_blocks):
            s = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q_offs, mask=q_mask, other=-1.0e30)
            e = tl.where(q_mask, tl.math.exp(s - max_s), 0.0)
            tl.store(weights_ptr + (t * m_blocks + m) * n_queries + q_offs, e, mask=q_mask)
            sum_e += e
        tl.debug_barrier()
        inv_sum = tl.where(q_mask, 1.0 / sum_e, 0.0)
        for m in range(m_blocks):
            e = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q_offs, mask=q_mask, other=0.0)
            tl.store(weights_ptr + (t * m_blocks + m) * n_queries + q_offs, e * inv_sum, mask=q_mask)
        tl.debug_barrier()

        # Pass 2: load each x once per block m and accumulate into all Q outputs.
        for h0 in range(0, hidden_size, block_h):
            offs = h0 + tl.arange(0, block_h)
            h_mask = offs < hidden_size
            acc = tl.zeros((q_pad, block_h), dtype=tl.float32)
            for m in range(m_blocks):
                if m < k_blocks:
                    x = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=h_mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(p_base + offs * stride_ph, mask=h_mask, other=0.0).to(tl.float32)
                ir = tl.load(inv_rms_ptr + t * m_blocks + m)
                w = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q_offs, mask=q_mask, other=0.0)
                acc += (w * ir)[:, None] * x[None, :]
            tl.store(
                out_ptr + t * stride_ot + q_offs[:, None] * stride_oq + offs[None, :] * stride_oh,
                acc,
                mask=q_mask[:, None] & h_mask[None, :],
            )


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
    q_pad: tl.constexpr,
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

    if n_queries == 1:
        for m in range(m_blocks):
            ir = tl.load(inv_rms_ptr + t * m_blocks + m)
            dot = 0.0
            for h0 in range(0, hidden_size, block_h):
                offs = h0 + tl.arange(0, block_h)
                mask = offs < hidden_size
                if m < k_blocks:
                    x = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(p_base + offs * stride_ph, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(do_base + offs * stride_oh, mask=mask, other=0.0).to(tl.float32)
                dot += tl.sum(dy * x, axis=0)
            tl.store(ds_ptr + t * m_blocks + m, dot * ir)
        tl.debug_barrier()

        wdw = 0.0
        for m in range(m_blocks):
            w = tl.load(weights_ptr + t * m_blocks + m)
            dw = tl.load(ds_ptr + t * m_blocks + m)
            wdw += w * dw
        for m in range(m_blocks):
            w = tl.load(weights_ptr + t * m_blocks + m)
            dw = tl.load(ds_ptr + t * m_blocks + m)
            tl.store(ds_ptr + t * m_blocks + m, w * (dw - wdw))
        tl.debug_barrier()

        for m in range(m_blocks):
            ir = tl.load(inv_rms_ptr + t * m_blocks + m)
            w = tl.load(weights_ptr + t * m_blocks + m)
            ds = tl.load(ds_ptr + t * m_blocks + m)
            ds_scaled = ds * inv_sqrt_h
            c_acc = 0.0
            for h0 in range(0, hidden_size, block_h):
                offs = h0 + tl.arange(0, block_h)
                mask = offs < hidden_size
                if m < k_blocks:
                    u = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=mask, other=0.0).to(tl.float32) * ir
                else:
                    u = tl.load(p_base + offs * stride_ph, mask=mask, other=0.0).to(tl.float32) * ir
                dy = tl.load(do_base + offs * stride_oh, mask=mask, other=0.0).to(tl.float32)
                qv = tl.load(queries_ptr + offs * stride_qh, mask=mask, other=0.0).to(tl.float32)
                du = w * dy + ds_scaled * qv
                c_acc += tl.sum(du * u, axis=0)
            c_m = c_acc / hidden_size

            for h0 in range(0, hidden_size, block_h):
                offs = h0 + tl.arange(0, block_h)
                mask = offs < hidden_size
                if m < k_blocks:
                    u = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=mask, other=0.0).to(tl.float32) * ir
                else:
                    u = tl.load(p_base + offs * stride_ph, mask=mask, other=0.0).to(tl.float32) * ir
                dy = tl.load(do_base + offs * stride_oh, mask=mask, other=0.0).to(tl.float32)
                qv = tl.load(queries_ptr + offs * stride_qh, mask=mask, other=0.0).to(tl.float32)
                du = w * dy + ds_scaled * qv
                dx = ir * (du - u * c_m)
                if m < k_blocks:
                    tl.store(dblocks_ptr + t * stride_dbt + m * stride_dbm + offs * stride_dbh, dx, mask=mask)
                else:
                    tl.store(dpartial_ptr + t * stride_dpt + offs * stride_dph, dx, mask=mask)
    else:
        q_offs = tl.arange(0, q_pad)
        q_mask = q_offs < n_queries

        # Step 1: dw[m, q] = sum_h dout[t, q, h] * u[t, m, h] in one pass over x per block m.
        for m in range(m_blocks):
            ir = tl.load(inv_rms_ptr + t * m_blocks + m)
            dots = tl.zeros((q_pad,), dtype=tl.float32)
            for h0 in range(0, hidden_size, block_h):
                offs = h0 + tl.arange(0, block_h)
                h_mask = offs < hidden_size
                if m < k_blocks:
                    x = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=h_mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(p_base + offs * stride_ph, mask=h_mask, other=0.0).to(tl.float32)
                dy = tl.load(
                    do_base + q_offs[:, None] * stride_oq + offs[None, :] * stride_oh,
                    mask=q_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                dots += tl.sum(dy * x[None, :], axis=1)
            tl.store(ds_ptr + (t * m_blocks + m) * n_queries + q_offs, dots * ir, mask=q_mask)
        tl.debug_barrier()

        # Step 2: vectorized softmax backward across all Q queries.
        wdw = tl.zeros((q_pad,), dtype=tl.float32)
        for m in range(m_blocks):
            w = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q_offs, mask=q_mask, other=0.0)
            dw = tl.load(ds_ptr + (t * m_blocks + m) * n_queries + q_offs, mask=q_mask, other=0.0)
            wdw += w * dw
        for m in range(m_blocks):
            w = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q_offs, mask=q_mask, other=0.0)
            dw = tl.load(ds_ptr + (t * m_blocks + m) * n_queries + q_offs, mask=q_mask, other=0.0)
            tl.store(ds_ptr + (t * m_blocks + m) * n_queries + q_offs, w * (dw - wdw), mask=q_mask)
        tl.debug_barrier()

        # Step 3: per block m, compute c_m and dx[m, h].
        for m in range(m_blocks):
            ir = tl.load(inv_rms_ptr + t * m_blocks + m)
            w = tl.load(weights_ptr + (t * m_blocks + m) * n_queries + q_offs, mask=q_mask, other=0.0)
            ds_scaled = (
                tl.load(ds_ptr + (t * m_blocks + m) * n_queries + q_offs, mask=q_mask, other=0.0) * inv_sqrt_h
            )
            c_acc = 0.0
            for h0 in range(0, hidden_size, block_h):
                offs = h0 + tl.arange(0, block_h)
                h_mask = offs < hidden_size
                if m < k_blocks:
                    u = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=h_mask, other=0.0).to(tl.float32) * ir
                else:
                    u = tl.load(p_base + offs * stride_ph, mask=h_mask, other=0.0).to(tl.float32) * ir
                dy = tl.load(
                    do_base + q_offs[:, None] * stride_oq + offs[None, :] * stride_oh,
                    mask=q_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                qv = tl.load(
                    queries_ptr + q_offs[:, None] * stride_qq + offs[None, :] * stride_qh,
                    mask=q_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                du = tl.sum(w[:, None] * dy + ds_scaled[:, None] * qv, axis=0)
                c_acc += tl.sum(du * u, axis=0)
            c_m = c_acc / hidden_size

            for h0 in range(0, hidden_size, block_h):
                offs = h0 + tl.arange(0, block_h)
                h_mask = offs < hidden_size
                if m < k_blocks:
                    u = tl.load(b_base + m * stride_bm + offs * stride_bh, mask=h_mask, other=0.0).to(tl.float32) * ir
                else:
                    u = tl.load(p_base + offs * stride_ph, mask=h_mask, other=0.0).to(tl.float32) * ir
                dy = tl.load(
                    do_base + q_offs[:, None] * stride_oq + offs[None, :] * stride_oh,
                    mask=q_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                qv = tl.load(
                    queries_ptr + q_offs[:, None] * stride_qq + offs[None, :] * stride_qh,
                    mask=q_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                du = tl.sum(w[:, None] * dy + ds_scaled[:, None] * qv, axis=0)
                dx = ir * (du - u * c_m)
                if m < k_blocks:
                    tl.store(dblocks_ptr + t * stride_dbt + m * stride_dbm + offs * stride_dbh, dx, mask=h_mask)
                else:
                    tl.store(dpartial_ptr + t * stride_dpt + offs * stride_dph, dx, mask=h_mask)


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
    q_pad: tl.constexpr,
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

    if n_queries == 1:
        acc = tl.zeros((block_h,), dtype=tl.float32)
        for t in range(t_start, t_end):
            for m in range(m_blocks):
                ir = tl.load(inv_rms_ptr + t * m_blocks + m)
                ds = tl.load(ds_ptr + t * m_blocks + m)
                if m < k_blocks:
                    x = tl.load(
                        blocks_ptr + t * stride_bt + m * stride_bm + offs * stride_bh, mask=mask, other=0.0
                    ).to(tl.float32)
                else:
                    x = tl.load(partial_ptr + t * stride_pt + offs * stride_ph, mask=mask, other=0.0).to(tl.float32)
                acc += (ds * ir * inv_sqrt_h) * x
        tl.store(
            dq_partial_ptr + chunk_id * hidden_size + offs,
            acc,
            mask=mask,
        )
    else:
        q_offs = tl.arange(0, q_pad)
        q_mask = q_offs < n_queries
        acc = tl.zeros((q_pad, block_h), dtype=tl.float32)
        for t in range(t_start, t_end):
            for m in range(m_blocks):
                ir = tl.load(inv_rms_ptr + t * m_blocks + m) * inv_sqrt_h
                ds_q = tl.load(
                    ds_ptr + (t * m_blocks + m) * n_queries + q_offs, mask=q_mask, other=0.0
                )
                if m < k_blocks:
                    x = tl.load(
                        blocks_ptr + t * stride_bt + m * stride_bm + offs * stride_bh, mask=mask, other=0.0
                    ).to(tl.float32)
                else:
                    x = tl.load(partial_ptr + t * stride_pt + offs * stride_ph, mask=mask, other=0.0).to(tl.float32)
                acc += (ds_q * ir)[:, None] * x[None, :]
        tl.store(
            dq_partial_ptr + (chunk_id * n_queries + q_offs[:, None]) * hidden_size + offs[None, :],
            acc,
            mask=q_mask[:, None] & mask[None, :],
        )


class _BlockAttnResFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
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

        q_pad = 1 if n_queries == 1 else triton.next_power_of_2(n_queries)
        block_h = _BLOCK_H_1Q if n_queries == 1 else _BLOCK_H_MQ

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
                q_pad=q_pad,
                hidden_size=hidden_size,
                eps=eps,
                inv_sqrt_h=hidden_size**-0.5,
                block_h=block_h,
                num_warps=4,
            )

        ctx.save_for_backward(b_flat, p_flat, q_f, inv_rms, weights)
        ctx.lead_shape = lead_shape
        ctx.b_dtype = block_states.dtype
        ctx.p_dtype = partial_block_states.dtype
        ctx.q_dtype = queries.dtype
        return out.view(*lead_shape, n_queries, hidden_size)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        b_flat, p_flat, q_f, inv_rms, weights = ctx.saved_tensors
        lead_shape = ctx.lead_shape
        n_tokens, k_blocks, hidden_size = b_flat.shape
        m_blocks = k_blocks + 1
        n_queries = q_f.shape[0]

        do_flat = grad_out.reshape(n_tokens, n_queries, hidden_size).contiguous()
        dblocks = torch.empty((n_tokens, k_blocks, hidden_size), device=b_flat.device, dtype=ctx.b_dtype)
        dpartial = torch.empty((n_tokens, hidden_size), device=p_flat.device, dtype=ctx.p_dtype)
        ds = torch.empty((n_tokens, m_blocks, n_queries), device=b_flat.device, dtype=torch.float32)

        q_pad = 1 if n_queries == 1 else triton.next_power_of_2(n_queries)
        block_h = _BLOCK_H_1Q if n_queries == 1 else _BLOCK_H_MQ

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
                q_pad=q_pad,
                hidden_size=hidden_size,
                inv_sqrt_h=hidden_size**-0.5,
                block_h=block_h,
                num_warps=4,
            )

        dq = None
        if ctx.needs_input_grad[2]:
            if n_tokens > 0:
                n_chunks = min(_DQ_CHUNKS, n_tokens)
                dq_block_h = _BLOCK_H_1Q if n_queries == 1 else _BLOCK_H_MQ
                dq_partial = torch.empty((n_chunks, n_queries, hidden_size), device=b_flat.device, dtype=torch.float32)
                grid_dq = (n_chunks, triton.cdiv(hidden_size, dq_block_h))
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
                    q_pad=q_pad,
                    hidden_size=hidden_size,
                    inv_sqrt_h=hidden_size**-0.5,
                    n_chunks=n_chunks,
                    block_h=dq_block_h,
                    num_warps=4,
                )
                dq = dq_partial.sum(dim=0).to(ctx.q_dtype)
            else:
                dq = torch.zeros((n_queries, hidden_size), device=b_flat.device, dtype=ctx.q_dtype)

        return (
            dblocks.view(*lead_shape, k_blocks, hidden_size),
            dpartial.view(*lead_shape, hidden_size),
            dq,
            None,
        )


def inkling2_block_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Return ``[..., Q, H]`` fp32 weighted block-residual outputs without materializing stacked blocks."""
    return _BlockAttnResFn.apply(block_states, partial_block_states, queries, float(eps))


class _BlockAttnResUnboundFn(torch.autograd.Function):
    """Same fused Triton block attention residual, returning a tuple of ``Q`` contiguous ``[..., H]`` tensors
    (``[Q, T, H]`` layout) so callers avoid ``.unbind(-2)`` strided views and downstream ``.contiguous()`` copies."""

    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ):
        lead_shape = partial_block_states.shape[:-1]
        hidden_size = partial_block_states.shape[-1]
        k_blocks = block_states.shape[-2]
        m_blocks = k_blocks + 1
        n_queries = queries.shape[0]
        n_tokens = partial_block_states.numel() // hidden_size

        b_flat = block_states.reshape(n_tokens, k_blocks, hidden_size)
        if b_flat.stride(-1) != 1:
            b_flat = b_flat.contiguous()
        p_flat = partial_block_states.reshape(n_tokens, hidden_size)
        if p_flat.stride(-1) != 1:
            p_flat = p_flat.contiguous()
        q_f = queries.float().contiguous()

        out = torch.empty((n_queries, n_tokens, hidden_size), device=b_flat.device, dtype=torch.float32)
        inv_rms = torch.empty((n_tokens, m_blocks), device=b_flat.device, dtype=torch.float32)
        weights = torch.empty((n_tokens, m_blocks, n_queries), device=b_flat.device, dtype=torch.float32)

        q_pad = 1 if n_queries == 1 else triton.next_power_of_2(n_queries)
        block_h = _BLOCK_H_1Q if n_queries == 1 else _BLOCK_H_MQ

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
                out.stride(1),
                out.stride(0),
                out.stride(2),
                n_tokens=n_tokens,
                k_blocks=k_blocks,
                m_blocks=m_blocks,
                n_queries=n_queries,
                q_pad=q_pad,
                hidden_size=hidden_size,
                eps=eps,
                inv_sqrt_h=hidden_size**-0.5,
                block_h=block_h,
                num_warps=4,
            )

        ctx.save_for_backward(b_flat, p_flat, q_f, inv_rms, weights)
        ctx.lead_shape = lead_shape
        ctx.b_dtype = block_states.dtype
        ctx.p_dtype = partial_block_states.dtype
        ctx.q_dtype = queries.dtype
        return tuple(out[q].view(*lead_shape, hidden_size) for q in range(n_queries))

    @staticmethod
    def backward(ctx, *grad_outs):
        b_flat, p_flat, q_f, inv_rms, weights = ctx.saved_tensors
        lead_shape = ctx.lead_shape
        n_tokens, k_blocks, hidden_size = b_flat.shape
        m_blocks = k_blocks + 1
        n_queries = q_f.shape[0]

        if n_queries == 1:
            g0 = grad_outs[0].reshape(n_tokens, hidden_size)
            if g0.stride(-1) != 1:
                g0 = g0.contiguous()
            do_qth = g0.unsqueeze(0)
        else:
            do_qth = torch.stack(
                [
                    g.reshape(n_tokens, hidden_size) if g is not None else b_flat.new_zeros(n_tokens, hidden_size, dtype=torch.float32)
                    for g in grad_outs
                ],
                dim=0,
            ).contiguous()

        dblocks = torch.empty((n_tokens, k_blocks, hidden_size), device=b_flat.device, dtype=ctx.b_dtype)
        dpartial = torch.empty((n_tokens, hidden_size), device=p_flat.device, dtype=ctx.p_dtype)
        ds = torch.empty((n_tokens, m_blocks, n_queries), device=b_flat.device, dtype=torch.float32)

        q_pad = 1 if n_queries == 1 else triton.next_power_of_2(n_queries)
        block_h = _BLOCK_H_1Q if n_queries == 1 else _BLOCK_H_MQ

        if n_tokens > 0:
            _block_attn_res_bwd_kernel[(n_tokens,)](
                b_flat,
                p_flat,
                q_f,
                do_qth,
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
                do_qth.stride(1),
                do_qth.stride(0),
                do_qth.stride(2),
                dblocks.stride(0),
                dblocks.stride(1),
                dblocks.stride(2),
                dpartial.stride(0),
                dpartial.stride(1),
                n_tokens=n_tokens,
                k_blocks=k_blocks,
                m_blocks=m_blocks,
                n_queries=n_queries,
                q_pad=q_pad,
                hidden_size=hidden_size,
                inv_sqrt_h=hidden_size**-0.5,
                block_h=block_h,
                num_warps=4,
            )

        dq = None
        if ctx.needs_input_grad[2]:
            if n_tokens > 0:
                n_chunks = min(_DQ_CHUNKS, n_tokens)
                dq_block_h = _BLOCK_H_1Q if n_queries == 1 else _BLOCK_H_MQ
                dq_partial = torch.empty((n_chunks, n_queries, hidden_size), device=b_flat.device, dtype=torch.float32)
                grid_dq = (n_chunks, triton.cdiv(hidden_size, dq_block_h))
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
                    q_pad=q_pad,
                    hidden_size=hidden_size,
                    inv_sqrt_h=hidden_size**-0.5,
                    n_chunks=n_chunks,
                    block_h=dq_block_h,
                    num_warps=4,
                )
                dq = dq_partial.sum(dim=0).to(ctx.q_dtype)
            else:
                dq = torch.zeros((n_queries, hidden_size), device=b_flat.device, dtype=ctx.q_dtype)

        return (
            dblocks.view(*lead_shape, k_blocks, hidden_size),
            dpartial.view(*lead_shape, hidden_size),
            dq,
            None,
        )


def inkling2_block_attention_residual_unbind(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, ...]:
    """Return a tuple of ``Q`` contiguous ``[..., H]`` fp32 weighted block-residual outputs."""
    return _BlockAttnResUnboundFn.apply(block_states, partial_block_states, queries, float(eps))
