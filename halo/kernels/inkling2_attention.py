"""Fused Triton FlashAttention for Inkling 2 and Inkling-2-Mini: compact ``[B, H, Q, R]`` relative logits loaded
on the fly in SRAM, online per-token zero-value attention sinks, sliding window, packed document isolation,
optional 2D key padding mask, and zero-atomic backward for ``(dQ, dK, dV, dRel, dSink)``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_RCP_LN2_F = 1.4426950408889634
_RCP_LN2 = tl.constexpr(1.4426950408889634)
# Tuned for Hopper/Blackwell SM90+ D=128: BM=64x64 + 8 warps + 3 stages for fwd; BN=32 + 3 stages for bwd.
_BM_FWD = 64
_BN_FWD = 64
_BM_BWD = 64
_BN_BWD = 32

_DOC_BOUNDS_ATTR = "_inkling2_doc_bounds"


def _doc_bounds(doc_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token ``(doc_start, doc_end)`` bounds for contiguous packed ``doc_ids`` ``[B, S]``."""
    compiling = torch.compiler.is_compiling()
    if not compiling:
        cached = getattr(doc_t, _DOC_BOUNDS_ATTR, None)
        if cached is not None and cached[0].device == doc_t.device:
            return cached
    b, s = doc_t.shape
    pos = torch.arange(s, device=doc_t.device, dtype=torch.int32).unsqueeze(0).expand(b, s)
    is_start = torch.ones((b, s), dtype=torch.bool, device=doc_t.device)
    if s > 1:
        is_start[:, 1:] = doc_t[:, 1:] != doc_t[:, :-1]
    doc_start = torch.where(is_start, pos, -1).cummax(dim=-1).values.contiguous()

    is_end = torch.ones((b, s), dtype=torch.bool, device=doc_t.device)
    if s > 1:
        is_end[:, :-1] = doc_t[:, :-1] != doc_t[:, 1:]
    doc_end = (torch.where(is_end, pos, s).flip(-1).cummin(dim=-1).values.flip(-1) + 1).contiguous()
    if not compiling:
        setattr(doc_t, _DOC_BOUNDS_ATTR, (doc_start, doc_end))
    return doc_start, doc_end


@triton.jit
def _inkling2_flash_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rel_ptr,
    sink_ptr,
    doc_ptr,
    doc_start_ptr,
    pad_ptr,
    out_ptr,
    lse_ptr,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_vd,
    stride_rb,
    stride_rh,
    stride_rs,
    stride_rr,
    stride_sb,
    stride_sh,
    stride_ss,
    stride_db,
    stride_ds,
    stride_pb,
    stride_ps,
    stride_ob,
    stride_oh,
    stride_os,
    stride_od,
    stride_lb,
    stride_lh,
    stride_ls,
    h_q: tl.constexpr,
    g: tl.constexpr,
    seq_len,
    rel_extent: tl.constexpr,
    scale_log2: tl.constexpr,
    window: tl.constexpr,
    has_doc: tl.constexpr,
    has_pad: tl.constexpr,
    head_dim: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
    out_dtype: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // h_q
    hq = pid_bh % h_q
    hkv = hq // g

    q_start = pid_m * bm
    offs_m = q_start + tl.arange(0, bm)
    offs_d = tl.arange(0, head_dim)
    m_mask = offs_m < seq_len

    q = tl.load(
        q_ptr + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd,
        mask=m_mask[:, None],
        other=0.0,
    )
    sink_log2 = (
        tl.load(sink_ptr + b * stride_sb + hq * stride_sh + offs_m * stride_ss, mask=m_mask, other=-1.0e9).to(
            tl.float32
        )
        * _RCP_LN2
    )

    if has_doc:
        doc_base = doc_ptr + b * stride_db
        doc_m = tl.load(doc_base + offs_m * stride_ds, mask=m_mask, other=-1)
    if has_pad:
        pad_base = pad_ptr + b * stride_pb

    # Online softmax starts at the per-token zero-value sink column (logit sink_i, value 0).
    m_i = sink_log2
    l_i = tl.full((bm,), 1.0, dtype=tl.float32)
    acc = tl.zeros((bm, head_dim), dtype=tl.float32)

    k_lo = 0
    if window > 0:
        k_lo = tl.maximum(0, q_start - window + 1)
    if has_doc:
        k_doc_lo = tl.load(doc_start_ptr + b * stride_db + tl.minimum(q_start, seq_len - 1) * stride_ds)
        k_lo = tl.maximum(k_lo, k_doc_lo)
    k_lo = (k_lo // bn) * bn
    k_hi = tl.minimum(seq_len, q_start + bm)

    k_base = k_ptr + b * stride_kb + hkv * stride_kh
    v_base = v_ptr + b * stride_vb + hkv * stride_vh
    rel_base = rel_ptr + b * stride_rb + hq * stride_rh

    for k_start in range(k_lo, k_hi, bn):
        offs_n = k_start + tl.arange(0, bn)
        n_mask = offs_n < seq_len
        dist = offs_m[:, None] - offs_n[None, :]

        valid = m_mask[:, None] & n_mask[None, :] & (dist >= 0)
        if window > 0:
            valid = valid & (dist < window)
        if has_doc:
            doc_n = tl.load(doc_base + offs_n * stride_ds, mask=n_mask, other=-2)
            valid = valid & (doc_m[:, None] == doc_n[None, :])
        if has_pad:
            pad_n = tl.load(pad_base + offs_n * stride_ps, mask=n_mask, other=0)
            valid = valid & (pad_n[None, :] > 0)

        k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd, mask=n_mask[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale_log2

        if (q_start - (k_start + bn - 1)) < rel_extent:
            rel_valid = valid & (dist < rel_extent)
            safe_dist = tl.where(rel_valid, dist, 0)
            rb = (
                tl.load(
                    rel_base + offs_m[:, None] * stride_rs + safe_dist * stride_rr,
                    mask=rel_valid,
                    other=0.0,
                ).to(tl.float32)
                * _RCP_LN2
            )
            qk = qk + rb

        qk = tl.where(valid, qk, -1.0e9)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.where(valid, tl.math.exp2(qk - m_ij[:, None]), 0.0)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(v_base + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd, mask=n_mask[:, None], other=0.0)
        acc = tl.dot(p.to(out_dtype), v, acc)
        m_i = m_ij

    out = acc / l_i[:, None]
    l_log2 = m_i + tl.math.log2(l_i)

    tl.store(
        out_ptr + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od,
        out.to(out_dtype),
        mask=m_mask[:, None],
    )
    tl.store(lse_ptr + b * stride_lb + hq * stride_lh + offs_m * stride_ls, l_log2, mask=m_mask)


@triton.jit
def _inkling2_flash_bwd_dq_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rel_ptr,
    sink_ptr,
    doc_ptr,
    doc_start_ptr,
    pad_ptr,
    out_ptr,
    do_ptr,
    lse_ptr,
    dq_ptr,
    drel_ptr,
    dsink_ptr,
    delta_ptr,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_vd,
    stride_rb,
    stride_rh,
    stride_rs,
    stride_rr,
    stride_sb,
    stride_sh,
    stride_ss,
    stride_db,
    stride_ds,
    stride_pb,
    stride_ps,
    stride_ob,
    stride_oh,
    stride_os,
    stride_od,
    stride_lb,
    stride_lh,
    stride_ls,
    h_q: tl.constexpr,
    g: tl.constexpr,
    seq_len,
    rel_extent: tl.constexpr,
    scale: tl.constexpr,
    scale_log2: tl.constexpr,
    window: tl.constexpr,
    has_doc: tl.constexpr,
    has_pad: tl.constexpr,
    head_dim: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
    out_dtype: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // h_q
    hq = pid_bh % h_q
    hkv = hq // g

    q_start = pid_m * bm
    offs_m = q_start + tl.arange(0, bm)
    offs_d = tl.arange(0, head_dim)
    m_mask = offs_m < seq_len

    q = tl.load(
        q_ptr + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd,
        mask=m_mask[:, None],
        other=0.0,
    )
    o = tl.load(
        out_ptr + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od,
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        do_ptr + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od,
        mask=m_mask[:, None],
        other=0.0,
    )
    l_log2 = tl.load(lse_ptr + b * stride_lb + hq * stride_lh + offs_m * stride_ls, mask=m_mask, other=0.0)
    sink_log2 = (
        tl.load(sink_ptr + b * stride_sb + hq * stride_sh + offs_m * stride_ss, mask=m_mask, other=-1.0e9).to(
            tl.float32
        )
        * _RCP_LN2
    )

    if has_doc:
        doc_base = doc_ptr + b * stride_db
        doc_m = tl.load(doc_base + offs_m * stride_ds, mask=m_mask, other=-1)
    if has_pad:
        pad_base = pad_ptr + b * stride_pb

    delta = tl.sum(do.to(tl.float32) * o, axis=1)
    tl.store(delta_ptr + b * stride_lb + hq * stride_lh + offs_m * stride_ls, delta, mask=m_mask)

    p_sink = tl.math.exp2(sink_log2 - l_log2)
    d_sink = -p_sink * delta
    tl.store(dsink_ptr + b * stride_sb + hq * stride_sh + offs_m * stride_ss, d_sink.to(out_dtype), mask=m_mask)

    dq = tl.zeros((bm, head_dim), dtype=tl.float32)
    k_lo = 0
    if window > 0:
        k_lo = tl.maximum(0, q_start - window + 1)
    if has_doc:
        k_doc_lo = tl.load(doc_start_ptr + b * stride_db + tl.minimum(q_start, seq_len - 1) * stride_ds)
        k_lo = tl.maximum(k_lo, k_doc_lo)
    k_lo = (k_lo // bn) * bn
    k_hi = tl.minimum(seq_len, q_start + bm)

    k_base = k_ptr + b * stride_kb + hkv * stride_kh
    v_base = v_ptr + b * stride_vb + hkv * stride_vh
    rel_base = rel_ptr + b * stride_rb + hq * stride_rh
    drel_base = drel_ptr + b * stride_rb + hq * stride_rh

    for k_start in range(k_lo, k_hi, bn):
        offs_n = k_start + tl.arange(0, bn)
        n_mask = offs_n < seq_len
        dist = offs_m[:, None] - offs_n[None, :]

        valid = m_mask[:, None] & n_mask[None, :] & (dist >= 0)
        if window > 0:
            valid = valid & (dist < window)
        if has_doc:
            doc_n = tl.load(doc_base + offs_n * stride_ds, mask=n_mask, other=-2)
            valid = valid & (doc_m[:, None] == doc_n[None, :])
        if has_pad:
            pad_n = tl.load(pad_base + offs_n * stride_ps, mask=n_mask, other=0)
            valid = valid & (pad_n[None, :] > 0)

        k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd, mask=n_mask[:, None], other=0.0)
        v = tl.load(v_base + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd, mask=n_mask[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)) * scale_log2
        has_rel = (q_start - (k_start + bn - 1)) < rel_extent
        if has_rel:
            rel_valid = valid & (dist < rel_extent)
            safe_dist = tl.where(rel_valid, dist, 0)
            rb = (
                tl.load(
                    rel_base + offs_m[:, None] * stride_rs + safe_dist * stride_rr,
                    mask=rel_valid,
                    other=0.0,
                ).to(tl.float32)
                * _RCP_LN2
            )
            qk = qk + rb

        p = tl.where(valid, tl.math.exp2(qk - l_log2[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])

        if has_rel:
            rel_valid = valid & (dist < rel_extent)
            safe_dist = tl.where(rel_valid, dist, 0)
            tl.store(
                drel_base + offs_m[:, None] * stride_rs + safe_dist * stride_rr,
                ds.to(out_dtype),
                mask=rel_valid,
            )

        dq = tl.dot(ds.to(out_dtype), k, dq)

    dq = dq * scale
    tl.store(
        dq_ptr + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd,
        dq.to(out_dtype),
        mask=m_mask[:, None],
    )


@triton.jit
def _inkling2_flash_bwd_dkdv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rel_ptr,
    doc_ptr,
    doc_end_ptr,
    pad_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    dk_ptr,
    dv_ptr,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_vd,
    stride_rb,
    stride_rh,
    stride_rs,
    stride_rr,
    stride_db,
    stride_ds,
    stride_pb,
    stride_ps,
    stride_ob,
    stride_oh,
    stride_os,
    stride_od,
    stride_lb,
    stride_lh,
    stride_ls,
    h_kv: tl.constexpr,
    g: tl.constexpr,
    seq_len,
    rel_extent: tl.constexpr,
    scale: tl.constexpr,
    scale_log2: tl.constexpr,
    window: tl.constexpr,
    has_doc: tl.constexpr,
    has_pad: tl.constexpr,
    head_dim: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
    out_dtype: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bkv = tl.program_id(1)
    b = pid_bkv // h_kv
    hkv = pid_bkv % h_kv

    k_start = pid_n * bn
    offs_n = k_start + tl.arange(0, bn)
    offs_d = tl.arange(0, head_dim)
    n_mask = offs_n < seq_len

    k = tl.load(
        k_ptr + b * stride_kb + hkv * stride_kh + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd,
        mask=n_mask[:, None],
        other=0.0,
    )
    v = tl.load(
        v_ptr + b * stride_vb + hkv * stride_vh + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd,
        mask=n_mask[:, None],
        other=0.0,
    )

    if has_doc:
        doc_base = doc_ptr + b * stride_db
        doc_n = tl.load(doc_base + offs_n * stride_ds, mask=n_mask, other=-2)
    if has_pad:
        pad_n = tl.load(pad_ptr + b * stride_pb + offs_n * stride_ps, mask=n_mask, other=0)

    dk = tl.zeros((bn, head_dim), dtype=tl.float32)
    dv = tl.zeros((bn, head_dim), dtype=tl.float32)

    q_lo = (k_start // bm) * bm
    q_hi = seq_len
    if window > 0:
        q_hi = tl.minimum(seq_len, k_start + bn - 1 + window)
    if has_doc:
        k_last = tl.minimum(k_start + bn - 1, seq_len - 1)
        q_doc_hi = tl.load(doc_end_ptr + b * stride_db + k_last * stride_ds)
        q_hi = tl.minimum(q_hi, q_doc_hi)

    for grp in range(g):
        hq = hkv * g + grp
        q_base = q_ptr + b * stride_qb + hq * stride_qh
        do_base = do_ptr + b * stride_ob + hq * stride_oh
        rel_base = rel_ptr + b * stride_rb + hq * stride_rh
        l_base = lse_ptr + b * stride_lb + hq * stride_lh
        d_base = delta_ptr + b * stride_lb + hq * stride_lh

        for q_start in range(q_lo, q_hi, bm):
            offs_m = q_start + tl.arange(0, bm)
            m_mask = offs_m < seq_len
            dist = offs_m[:, None] - offs_n[None, :]

            valid = m_mask[:, None] & n_mask[None, :] & (dist >= 0)
            if window > 0:
                valid = valid & (dist < window)
            if has_doc:
                doc_m = tl.load(doc_base + offs_m * stride_ds, mask=m_mask, other=-1)
                valid = valid & (doc_m[:, None] == doc_n[None, :])
            if has_pad:
                valid = valid & (pad_n[None, :] > 0)

            q = tl.load(
                q_base + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd, mask=m_mask[:, None], other=0.0
            )
            do = tl.load(
                do_base + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od, mask=m_mask[:, None], other=0.0
            )
            l_log2 = tl.load(l_base + offs_m * stride_ls, mask=m_mask, other=0.0)
            delta = tl.load(d_base + offs_m * stride_ls, mask=m_mask, other=0.0)

            qk = tl.dot(q, tl.trans(k)) * scale_log2
            if (q_start - (k_start + bn - 1)) < rel_extent:
                rel_valid = valid & (dist < rel_extent)
                safe_dist = tl.where(rel_valid, dist, 0)
                rb = (
                    tl.load(
                        rel_base + offs_m[:, None] * stride_rs + safe_dist * stride_rr,
                        mask=rel_valid,
                        other=0.0,
                    ).to(tl.float32)
                    * _RCP_LN2
                )
                qk = qk + rb

            p = tl.where(valid, tl.math.exp2(qk - l_log2[:, None]), 0.0)
            dv = tl.dot(tl.trans(p.to(out_dtype)), do, dv)

            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dk = tl.dot(tl.trans(ds.to(out_dtype)), q, dk)

    dk = dk * scale
    tl.store(
        dk_ptr + b * stride_kb + hkv * stride_kh + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd,
        dk.to(out_dtype),
        mask=n_mask[:, None],
    )
    tl.store(
        dv_ptr + b * stride_vb + hkv * stride_vh + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd,
        dv.to(out_dtype),
        mask=n_mask[:, None],
    )


def _triton_dtype(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return tl.bfloat16
    if dtype == torch.float16:
        return tl.float16
    raise ValueError(f"inkling2_flash_attention expects bf16 or fp16, got {dtype}")


def _ensure_last_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


class _Inkling2FlashAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel_logits: torch.Tensor,
        sinks: torch.Tensor,
        scale: float,
        sliding_window: int,
        doc_ids: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        q = _ensure_last_contiguous(q)
        k = _ensure_last_contiguous(k)
        v = _ensure_last_contiguous(v)
        rel_src = getattr(rel_logits, "_inkling2_rel_source", None)
        rel_logits = _ensure_last_contiguous(rel_logits)
        sinks = _ensure_last_contiguous(sinks)

        batch, h_q, seq_len, head_dim = q.shape
        h_kv = k.shape[1]
        rel_extent = rel_logits.shape[-1]
        g = h_q // h_kv
        out_dtype = _triton_dtype(q.dtype)

        # Write output directly in [B, S, H_q, D] layout to avoid an extra transpose+contiguous copy.
        out = torch.empty((batch, seq_len, h_q, head_dim), device=q.device, dtype=q.dtype)
        lse = torch.empty((batch, h_q, seq_len), device=q.device, dtype=torch.float32)

        has_doc = doc_ids is not None
        if has_doc:
            doc_t = doc_ids.to(device=q.device, dtype=torch.int32).contiguous()
            doc_start, doc_end = _doc_bounds(doc_t)
            stride_db, stride_ds = doc_t.stride(0), doc_t.stride(1)
        else:
            doc_t = sinks
            doc_start = sinks
            doc_end = sinks
            stride_db, stride_ds = 0, 0

        has_pad = key_padding_mask is not None
        if has_pad:
            pad_t = key_padding_mask.to(device=q.device, dtype=torch.int32).contiguous()
            stride_pb, stride_ps = pad_t.stride(0), pad_t.stride(1)
        else:
            pad_t = sinks
            stride_pb, stride_ps = 0, 0

        grid = (triton.cdiv(seq_len, _BM_FWD), batch * h_q)
        _inkling2_flash_fwd_kernel[grid](
            q,
            k,
            v,
            rel_logits,
            sinks,
            doc_t,
            doc_start,
            pad_t,
            out,
            lse,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            rel_logits.stride(0),
            rel_logits.stride(1),
            rel_logits.stride(2),
            rel_logits.stride(3),
            sinks.stride(0),
            sinks.stride(1),
            sinks.stride(2),
            stride_db,
            stride_ds,
            stride_pb,
            stride_ps,
            out.stride(0),
            out.stride(2),
            out.stride(1),
            out.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            h_q=h_q,
            g=g,
            seq_len=seq_len,
            rel_extent=rel_extent,
            scale_log2=scale * _RCP_LN2_F,
            window=sliding_window,
            has_doc=has_doc,
            has_pad=has_pad,
            head_dim=head_dim,
            bm=_BM_FWD,
            bn=_BN_FWD,
            out_dtype=out_dtype,
            num_warps=8,
            num_stages=3,
        )
        ctx.save_for_backward(
            q,
            k,
            v,
            None if rel_src is not None else rel_logits,
            rel_src[0] if rel_src is not None else None,
            rel_src[1] if rel_src is not None else None,
            sinks,
            out,
            lse,
            doc_t if has_doc else None,
            doc_start if has_doc else None,
            doc_end if has_doc else None,
            pad_t if has_pad else None,
        )
        ctx.scale = scale
        ctx.sliding_window = sliding_window
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, rel_logits, rel_states_det, rel_proj_det, sinks, out, lse, doc_t, doc_start, doc_end, pad_t = (
            ctx.saved_tensors
        )
        if rel_logits is None:
            rel_logits = _ensure_last_contiguous((rel_states_det @ rel_proj_det).transpose(1, 2))
        do = grad_out.contiguous()

        batch, h_q, seq_len, head_dim = q.shape
        h_kv = k.shape[1]
        rel_extent = rel_logits.shape[-1]
        g = h_q // h_kv
        out_dtype = _triton_dtype(q.dtype)

        has_doc = doc_t is not None
        if has_doc:
            stride_db, stride_ds = doc_t.stride(0), doc_t.stride(1)
        else:
            doc_t = sinks
            doc_start = sinks
            doc_end = sinks
            stride_db, stride_ds = 0, 0

        has_pad = pad_t is not None
        if has_pad:
            stride_pb, stride_ps = pad_t.stride(0), pad_t.stride(1)
        else:
            pad_t = sinks
            stride_pb, stride_ps = 0, 0

        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        drel = torch.zeros_like(rel_logits)
        dsink = torch.empty_like(sinks)
        delta = torch.empty_like(lse)

        _inkling2_flash_bwd_dq_kernel[(triton.cdiv(seq_len, _BM_BWD), batch * h_q)](
            q,
            k,
            v,
            rel_logits,
            sinks,
            doc_t,
            doc_start,
            pad_t,
            out,
            do,
            lse,
            dq,
            drel,
            dsink,
            delta,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            rel_logits.stride(0),
            rel_logits.stride(1),
            rel_logits.stride(2),
            rel_logits.stride(3),
            sinks.stride(0),
            sinks.stride(1),
            sinks.stride(2),
            stride_db,
            stride_ds,
            stride_pb,
            stride_ps,
            out.stride(0),
            out.stride(2),
            out.stride(1),
            out.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            h_q=h_q,
            g=g,
            seq_len=seq_len,
            rel_extent=rel_extent,
            scale=ctx.scale,
            scale_log2=ctx.scale * _RCP_LN2_F,
            window=ctx.sliding_window,
            has_doc=has_doc,
            has_pad=has_pad,
            head_dim=head_dim,
            bm=_BM_BWD,
            bn=_BN_BWD,
            out_dtype=out_dtype,
            num_warps=4,
            num_stages=3,
        )
        _inkling2_flash_bwd_dkdv_kernel[(triton.cdiv(seq_len, _BN_BWD), batch * h_kv)](
            q,
            k,
            v,
            rel_logits,
            doc_t,
            doc_end,
            pad_t,
            do,
            lse,
            delta,
            dk,
            dv,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            rel_logits.stride(0),
            rel_logits.stride(1),
            rel_logits.stride(2),
            rel_logits.stride(3),
            stride_db,
            stride_ds,
            stride_pb,
            stride_ps,
            out.stride(0),
            out.stride(2),
            out.stride(1),
            out.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            h_kv=h_kv,
            g=g,
            seq_len=seq_len,
            rel_extent=rel_extent,
            scale=ctx.scale,
            scale_log2=ctx.scale * _RCP_LN2_F,
            window=ctx.sliding_window,
            has_doc=has_doc,
            has_pad=has_pad,
            head_dim=head_dim,
            bm=_BM_BWD,
            bn=_BN_BWD,
            out_dtype=out_dtype,
            num_warps=4,
            num_stages=3,
        )
        return dq, dk, dv, drel, dsink, None, None, None, None


def inkling2_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    sliding_window: int | None = None,
    doc_ids: torch.Tensor | None = None,
    key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``[B, S, H_q, D]`` matching Halo's ``inkling2_relative_flex_attention`` contract."""
    return _Inkling2FlashAttentionFn.apply(
        query,
        key,
        value,
        position_bias,
        sinks,
        scaling,
        0 if sliding_window is None else int(sliding_window),
        doc_ids,
        key_padding_mask,
    )
