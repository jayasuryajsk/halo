"""Fused Blackwell/Hopper Triton FlashAttention with Relative Position Bias + Per-Token Sinks
for Thinking Machines Inkling 2 Mini (``inkling2_loop``).

Eliminates the O(S^2) HBM attention matrix, O(S^2) ``gather`` + ``masked_fill`` of relative
position bias, and ``GatherBackward0`` / ``SoftmaxBackward0`` bottlenecks:
  - Online softmax initialized at ``m_i = sink_i, l_i = 1.0`` (exact per-token attention sink!)
  - Relative position bias ``rel_logits[b, h, q, q - k]`` loaded on-the-fly in SRAM for
    ``0 <= q - k < rel_extent`` (O(S * 1024) memory instead of O(S^2)!)
  - Sliding-window loop bounds (O(S * 1024) linear compute on 20/24 layers!)
  - Exact backward for ``dQ, dK, dV, d_rel_logits, d_sinks`` with ZERO atomics.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_RCP_LN2_F = 1.4426950408889634
_RCP_LN2 = tl.constexpr(1.4426950408889634)


@triton.jit
def _inkling_flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, REL_ptr, SINK_ptr, DOC_ptr, O_ptr, L_ptr,
    stride_qb, stride_qh, stride_qs, stride_qd,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_vb, stride_vh, stride_vs, stride_vd,
    stride_rb, stride_rh, stride_rs, stride_rr,
    stride_sb, stride_sh, stride_ss,
    stride_db, stride_ds,
    stride_ob, stride_oh, stride_os, stride_od,
    stride_lb, stride_lh, stride_ls,
    H_q: tl.constexpr, G: tl.constexpr, S, R: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    WINDOW: tl.constexpr,
    HAS_DOC: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_q
    hq = pid_bh % H_q
    hkv = hq // G

    q_start = pid_m * BM
    offs_m = q_start + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    m_mask = offs_m < S

    q_ptrs = Q_ptr + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

    sink_ptrs = SINK_ptr + b * stride_sb + hq * stride_sh + offs_m * stride_ss
    sink_log2 = tl.load(sink_ptrs, mask=m_mask, other=-1.0e9).to(tl.float32) * _RCP_LN2

    if HAS_DOC:
        doc_base = DOC_ptr + b * stride_db
        doc_m = tl.load(doc_base + offs_m * stride_ds, mask=m_mask, other=-1)

    # Initialize online softmax with the per-token zero-value attention sink!
    m_i = sink_log2
    l_i = tl.where(m_mask, 1.0, 1.0)
    acc = tl.zeros((BM, D), dtype=tl.float32)

    k_lo = 0
    if WINDOW > 0:
        k_lo = tl.maximum(0, q_start - WINDOW + 1)
        k_lo = (k_lo // BN) * BN
    k_hi = tl.minimum(S, q_start + BM)

    k_base = K_ptr + b * stride_kb + hkv * stride_kh
    v_base = V_ptr + b * stride_vb + hkv * stride_vh
    rel_base = REL_ptr + b * stride_rb + hq * stride_rh

    for k_start in range(k_lo, k_hi, BN):
        offs_n = k_start + tl.arange(0, BN)
        n_mask = offs_n < S
        dist = offs_m[:, None] - offs_n[None, :]

        valid = m_mask[:, None] & n_mask[None, :] & (dist >= 0)
        if WINDOW > 0:
            valid = valid & (dist < WINDOW)
        if HAS_DOC:
            doc_n = tl.load(doc_base + offs_n * stride_ds, mask=n_mask, other=-2)
            valid = valid & (doc_m[:, None] == doc_n[None, :])

        k_ptrs = k_base + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * SCALE_LOG2

        # Add relative position bias on-the-fly for tiles intersecting 0 <= dist < R
        if (q_start - (k_start + BN - 1)) < R:
            rel_valid = valid & (dist < R)
            safe_dist = tl.where(rel_valid, dist, 0)
            rel_ptrs = rel_base + offs_m[:, None] * stride_rs + safe_dist * stride_rr
            rb = tl.load(rel_ptrs, mask=rel_valid, other=0.0).to(tl.float32) * _RCP_LN2
            qk = qk + rb

        qk = tl.where(valid, qk, -1.0e9)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = v_base + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij

    out = acc / l_i[:, None]
    l_log2 = m_i + tl.math.log2(l_i)

    o_ptrs = O_ptr + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out.to(tl.bfloat16), mask=m_mask[:, None])
    l_ptrs = L_ptr + b * stride_lb + hq * stride_lh + offs_m * stride_ls
    tl.store(l_ptrs, l_log2, mask=m_mask)


@triton.jit
def _inkling_flash_bwd_dq_kernel(
    Q_ptr, K_ptr, V_ptr, REL_ptr, SINK_ptr, DOC_ptr, O_ptr, dO_ptr, L_ptr,
    dQ_ptr, dREL_ptr, dSINK_ptr, D_ptr,
    stride_qb, stride_qh, stride_qs, stride_qd,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_vb, stride_vh, stride_vs, stride_vd,
    stride_rb, stride_rh, stride_rs, stride_rr,
    stride_sb, stride_sh, stride_ss,
    stride_db, stride_ds,
    stride_ob, stride_oh, stride_os, stride_od,
    stride_lb, stride_lh, stride_ls,
    H_q: tl.constexpr, G: tl.constexpr, S, R: tl.constexpr,
    SCALE: tl.constexpr, SCALE_LOG2: tl.constexpr,
    WINDOW: tl.constexpr,
    HAS_DOC: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_q
    hq = pid_bh % H_q
    hkv = hq // G

    q_start = pid_m * BM
    offs_m = q_start + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    m_mask = offs_m < S

    q = tl.load(Q_ptr + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd,
                mask=m_mask[:, None], other=0.0)
    o = tl.load(O_ptr + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od,
                mask=m_mask[:, None], other=0.0).to(tl.float32)
    do = tl.load(dO_ptr + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od,
                 mask=m_mask[:, None], other=0.0)
    l_log2 = tl.load(L_ptr + b * stride_lb + hq * stride_lh + offs_m * stride_ls, mask=m_mask, other=0.0)
    sink_log2 = tl.load(SINK_ptr + b * stride_sb + hq * stride_sh + offs_m * stride_ss, mask=m_mask, other=-1.0e9).to(tl.float32) * _RCP_LN2

    if HAS_DOC:
        doc_base = DOC_ptr + b * stride_db
        doc_m = tl.load(doc_base + offs_m * stride_ds, mask=m_mask, other=-1)

    # Delta_i = sum_d (dO_i * O_i)
    delta = tl.sum(do.to(tl.float32) * o, axis=1)
    tl.store(D_ptr + b * stride_lb + hq * stride_lh + offs_m * stride_ls, delta, mask=m_mask)

    # Exact sink gradient: dL/dsink_i = -P_sink_i * Delta_i
    p_sink = tl.math.exp2(sink_log2 - l_log2)
    d_sink = -p_sink * delta
    tl.store(dSINK_ptr + b * stride_sb + hq * stride_sh + offs_m * stride_ss, d_sink.to(tl.bfloat16), mask=m_mask)

    dq = tl.zeros((BM, D), dtype=tl.float32)
    k_lo = 0
    if WINDOW > 0:
        k_lo = tl.maximum(0, q_start - WINDOW + 1)
        k_lo = (k_lo // BN) * BN
    k_hi = tl.minimum(S, q_start + BM)

    k_base = K_ptr + b * stride_kb + hkv * stride_kh
    v_base = V_ptr + b * stride_vb + hkv * stride_vh
    rel_base = REL_ptr + b * stride_rb + hq * stride_rh
    drel_base = dREL_ptr + b * stride_rb + hq * stride_rh

    for k_start in range(k_lo, k_hi, BN):
        offs_n = k_start + tl.arange(0, BN)
        n_mask = offs_n < S
        dist = offs_m[:, None] - offs_n[None, :]

        valid = m_mask[:, None] & n_mask[None, :] & (dist >= 0)
        if WINDOW > 0:
            valid = valid & (dist < WINDOW)
        if HAS_DOC:
            doc_n = tl.load(doc_base + offs_n * stride_ds, mask=n_mask, other=-2)
            valid = valid & (doc_m[:, None] == doc_n[None, :])

        k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd, mask=n_mask[:, None], other=0.0)
        v = tl.load(v_base + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd, mask=n_mask[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)) * SCALE_LOG2
        has_rel = (q_start - (k_start + BN - 1)) < R
        if has_rel:
            rel_valid = valid & (dist < R)
            safe_dist = tl.where(rel_valid, dist, 0)
            rb = tl.load(rel_base + offs_m[:, None] * stride_rs + safe_dist * stride_rr,
                         mask=rel_valid, other=0.0).to(tl.float32) * _RCP_LN2
            qk = qk + rb

        p = tl.where(valid, tl.math.exp2(qk - l_log2[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])

        if has_rel:
            rel_valid = valid & (dist < R)
            safe_dist = tl.where(rel_valid, dist, 0)
            tl.store(drel_base + offs_m[:, None] * stride_rs + safe_dist * stride_rr,
                     ds.to(tl.bfloat16), mask=rel_valid)

        dq = tl.dot(ds.to(tl.bfloat16), k, dq)

    dq = dq * SCALE
    tl.store(dQ_ptr + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd,
             dq.to(tl.bfloat16), mask=m_mask[:, None])


@triton.jit
def _inkling_flash_bwd_dkdv_kernel(
    Q_ptr, K_ptr, V_ptr, REL_ptr, DOC_ptr, dO_ptr, L_ptr, D_ptr,
    dK_ptr, dV_ptr,
    stride_qb, stride_qh, stride_qs, stride_qd,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_vb, stride_vh, stride_vs, stride_vd,
    stride_rb, stride_rh, stride_rs, stride_rr,
    stride_db, stride_ds,
    stride_ob, stride_oh, stride_os, stride_od,
    stride_lb, stride_lh, stride_ls,
    H_kv: tl.constexpr, G: tl.constexpr, S, R: tl.constexpr,
    SCALE: tl.constexpr, SCALE_LOG2: tl.constexpr,
    WINDOW: tl.constexpr,
    HAS_DOC: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bkv = tl.program_id(1)
    b = pid_bkv // H_kv
    hkv = pid_bkv % H_kv

    k_start = pid_n * BN
    offs_n = k_start + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    n_mask = offs_n < S

    k = tl.load(K_ptr + b * stride_kb + hkv * stride_kh + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd,
                mask=n_mask[:, None], other=0.0)
    v = tl.load(V_ptr + b * stride_vb + hkv * stride_vh + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd,
                mask=n_mask[:, None], other=0.0)

    if HAS_DOC:
        doc_base = DOC_ptr + b * stride_db
        doc_n = tl.load(doc_base + offs_n * stride_ds, mask=n_mask, other=-2)

    dk = tl.zeros((BN, D), dtype=tl.float32)
    dv = tl.zeros((BN, D), dtype=tl.float32)

    q_lo = (k_start // BM) * BM
    q_hi = S
    if WINDOW > 0:
        q_hi = tl.minimum(S, k_start + BN - 1 + WINDOW)

    for g in range(G):
        hq = hkv * G + g
        q_base = Q_ptr + b * stride_qb + hq * stride_qh
        do_base = dO_ptr + b * stride_ob + hq * stride_oh
        rel_base = REL_ptr + b * stride_rb + hq * stride_rh
        l_base = L_ptr + b * stride_lb + hq * stride_lh
        d_base = D_ptr + b * stride_lb + hq * stride_lh

        for q_start in range(q_lo, q_hi, BM):
            offs_m = q_start + tl.arange(0, BM)
            m_mask = offs_m < S
            dist = offs_m[:, None] - offs_n[None, :]

            valid = m_mask[:, None] & n_mask[None, :] & (dist >= 0)
            if WINDOW > 0:
                valid = valid & (dist < WINDOW)
            if HAS_DOC:
                doc_m = tl.load(doc_base + offs_m * stride_ds, mask=m_mask, other=-1)
                valid = valid & (doc_m[:, None] == doc_n[None, :])

            q = tl.load(q_base + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd, mask=m_mask[:, None], other=0.0)
            do = tl.load(do_base + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od, mask=m_mask[:, None], other=0.0)
            l_log2 = tl.load(l_base + offs_m * stride_ls, mask=m_mask, other=0.0)
            delta = tl.load(d_base + offs_m * stride_ls, mask=m_mask, other=0.0)

            qk = tl.dot(q, tl.trans(k)) * SCALE_LOG2
            if (q_start - (k_start + BN - 1)) < R:
                rel_valid = valid & (dist < R)
                safe_dist = tl.where(rel_valid, dist, 0)
                rb = tl.load(rel_base + offs_m[:, None] * stride_rs + safe_dist * stride_rr,
                             mask=rel_valid, other=0.0).to(tl.float32) * _RCP_LN2
                qk = qk + rb

            p = tl.where(valid, tl.math.exp2(qk - l_log2[:, None]), 0.0)
            dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)

            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dk = tl.dot(tl.trans(ds.to(tl.bfloat16)), q, dk)

    dk = dk * SCALE
    tl.store(dK_ptr + b * stride_kb + hkv * stride_kh + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd,
             dk.to(tl.bfloat16), mask=n_mask[:, None])
    tl.store(dV_ptr + b * stride_vb + hkv * stride_vh + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd,
             dv.to(tl.bfloat16), mask=n_mask[:, None])


@torch.library.custom_op("fuse::inkling_flash_attn_fwd", mutates_args=())
def _inkling_flash_attn_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
    sliding_window: int,
    doc_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    rel_logits = rel_logits.contiguous()
    sinks = sinks.contiguous()
    B, H_q, S, D = q.shape
    H_kv = k.shape[1]
    R = rel_logits.shape[-1]
    G = H_q // H_kv
    out = torch.empty_like(q)
    L = torch.empty((B, H_q, S), device=q.device, dtype=torch.float32)
    has_doc = doc_ids is not None
    if has_doc:
        doc_t = doc_ids.to(device=q.device, dtype=torch.int32).contiguous()
        stride_db, stride_ds = doc_t.stride(0), doc_t.stride(1)
    else:
        doc_t = sinks
        stride_db, stride_ds = 0, 0
    BM, BN = 64, 64
    grid = (triton.cdiv(S, BM), B * H_q)
    _inkling_flash_fwd_kernel[grid](
        q, k, v, rel_logits, sinks, doc_t, out, L,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        rel_logits.stride(0), rel_logits.stride(1), rel_logits.stride(2), rel_logits.stride(3),
        sinks.stride(0), sinks.stride(1), sinks.stride(2),
        stride_db, stride_ds,
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        L.stride(0), L.stride(1), L.stride(2),
        H_q=H_q, G=G, S=S, R=R,
        SCALE_LOG2=scale * _RCP_LN2_F,
        WINDOW=sliding_window,
        HAS_DOC=has_doc,
        D=D, BM=BM, BN=BN,
        num_warps=4, num_stages=2,
    )
    return out, L


@_inkling_flash_attn_fwd_op.register_fake
def _inkling_flash_attn_fwd_fake(q, k, v, rel_logits, sinks, scale, sliding_window, doc_ids=None):
    B, H_q, S, D = q.shape
    return (
        torch.empty(q.shape, device=q.device, dtype=q.dtype),
        torch.empty((B, H_q, S), device=q.device, dtype=torch.float32),
    )


@torch.library.custom_op("fuse::inkling_flash_attn_bwd", mutates_args=())
def _inkling_flash_attn_bwd_op(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    L: torch.Tensor,
    scale: float,
    sliding_window: int,
    doc_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    do = do.contiguous()
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    rel_logits = rel_logits.contiguous()
    sinks = sinks.contiguous()
    out = out.contiguous()
    B, H_q, S, D = q.shape
    H_kv = k.shape[1]
    R = rel_logits.shape[-1]
    G = H_q // H_kv

    has_doc = doc_ids is not None
    if has_doc:
        doc_t = doc_ids.to(device=q.device, dtype=torch.int32).contiguous()
        stride_db, stride_ds = doc_t.stride(0), doc_t.stride(1)
    else:
        doc_t = sinks
        stride_db, stride_ds = 0, 0

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    drel = torch.zeros_like(rel_logits)
    dsink = torch.empty_like(sinks)
    delta = torch.empty_like(L)

    BM, BN = 64, 64
    _inkling_flash_bwd_dq_kernel[(triton.cdiv(S, BM), B * H_q)](
        q, k, v, rel_logits, sinks, doc_t, out, do, L,
        dq, drel, dsink, delta,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        rel_logits.stride(0), rel_logits.stride(1), rel_logits.stride(2), rel_logits.stride(3),
        sinks.stride(0), sinks.stride(1), sinks.stride(2),
        stride_db, stride_ds,
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        L.stride(0), L.stride(1), L.stride(2),
        H_q=H_q, G=G, S=S, R=R,
        SCALE=scale, SCALE_LOG2=scale * _RCP_LN2_F,
        WINDOW=sliding_window, HAS_DOC=has_doc, D=D, BM=BM, BN=BN,
        num_warps=4, num_stages=2,
    )
    _inkling_flash_bwd_dkdv_kernel[(triton.cdiv(S, BN), B * H_kv)](
        q, k, v, rel_logits, doc_t, do, L, delta,
        dk, dv,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        rel_logits.stride(0), rel_logits.stride(1), rel_logits.stride(2), rel_logits.stride(3),
        stride_db, stride_ds,
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        L.stride(0), L.stride(1), L.stride(2),
        H_kv=H_kv, G=G, S=S, R=R,
        SCALE=scale, SCALE_LOG2=scale * _RCP_LN2_F,
        WINDOW=sliding_window, HAS_DOC=has_doc, D=D, BM=BM, BN=BN,
        num_warps=4, num_stages=2,
    )
    return dq, dk, dv, drel, dsink


@_inkling_flash_attn_bwd_op.register_fake
def _inkling_flash_attn_bwd_fake(do, q, k, v, rel_logits, sinks, out, L, scale, sliding_window, doc_ids=None):
    return (
        torch.empty(q.shape, device=q.device, dtype=q.dtype),
        torch.empty(k.shape, device=k.device, dtype=k.dtype),
        torch.empty(v.shape, device=v.device, dtype=v.dtype),
        torch.empty(rel_logits.shape, device=rel_logits.device, dtype=rel_logits.dtype),
        torch.empty(sinks.shape, device=sinks.device, dtype=sinks.dtype),
    )


def _setup_context(ctx, inputs, output):
    q, k, v, rel_logits, sinks, scale, sliding_window, doc_ids = inputs
    out, L = output
    ctx.save_for_backward(q, k, v, rel_logits, sinks, out, L, doc_ids)
    ctx.scale = scale
    ctx.sliding_window = sliding_window


def _backward(ctx, grad_out, _grad_L):
    q, k, v, rel_logits, sinks, out, L, doc_ids = ctx.saved_tensors
    dq, dk, dv, drel, dsink = _inkling_flash_attn_bwd_op(
        grad_out, q, k, v, rel_logits, sinks, out, L, ctx.scale, ctx.sliding_window, doc_ids
    )
    return dq, dk, dv, drel, dsink, None, None, None


_inkling_flash_attn_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def inkling_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
    sliding_window: int,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``[B, S, H_q, D]`` matching HF's ``eager_attention_forward`` layout."""
    out, _ = _inkling_flash_attn_fwd_op(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        rel_logits.contiguous(),
        sinks.contiguous(),
        scale,
        sliding_window,
        doc_ids,
    )
    return out.transpose(1, 2)
