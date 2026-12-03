"""Fused Triton kernels for Inkling 2 and Inkling-2-Mini per-layer ops:
- ``inkling2_unweighted_rmsnorm`` (V norm)
- ``inkling2_dual_rmsnorm_cat`` and ``inkling2_message_gate_mix`` (``MessageGate``)
- ``inkling2_sigmoid_gate_mul`` (``GatedOutputProjection``)
- ``inkling2_l2_clip`` (``L2Clip``, ``ScaledL2Clip``, ``LogScaledL2Clip``)
- ``inkling2_short_conv`` and ``inkling2_dynamic_short_conv`` (``[B, S, H]`` depthwise causal convolutions)
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_REDUCE_CHUNKS = 64


# ---------------------------------------------------------------------------
# 1. Unweighted RMSNorm
# ---------------------------------------------------------------------------


@triton.jit
def _unweighted_rmsnorm_fwd_kernel(
    x_ptr,
    out_ptr,
    inv_rms_ptr,
    stride_x,
    stride_o,
    d_size: tl.constexpr,
    eps: tl.constexpr,
    block_d: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = x_ptr + row * stride_x
    o_base = out_ptr + row * stride_o

    ss = 0.0
    for d0 in range(0, d_size, block_d):
        offs = d0 + tl.arange(0, block_d)
        mask = offs < d_size
        x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)
    inv_rms = 1.0 / tl.sqrt(ss / d_size + eps)
    tl.store(inv_rms_ptr + row, inv_rms)

    for d0 in range(0, d_size, block_d):
        offs = d0 + tl.arange(0, block_d)
        mask = offs < d_size
        x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(o_base + offs, x * inv_rms, mask=mask)


@triton.jit
def _unweighted_rmsnorm_bwd_kernel(
    x_ptr,
    dout_ptr,
    inv_rms_ptr,
    dx_ptr,
    stride_x,
    stride_do,
    stride_dx,
    d_size: tl.constexpr,
    block_d: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = x_ptr + row * stride_x
    do_base = dout_ptr + row * stride_do
    dx_base = dx_ptr + row * stride_dx
    ir = tl.load(inv_rms_ptr + row)

    dot = 0.0
    for d0 in range(0, d_size, block_d):
        offs = d0 + tl.arange(0, block_d)
        mask = offs < d_size
        x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32)
        dot += tl.sum(dy * (x * ir), axis=0)
    c = dot / d_size

    for d0 in range(0, d_size, block_d):
        offs = d0 + tl.arange(0, block_d)
        mask = offs < d_size
        x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32)
        u = x * ir
        tl.store(dx_base + offs, ir * (dy - u * c), mask=mask)


class _UnweightedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        d_size = orig_shape[-1]
        x2 = x.reshape(-1, d_size)
        if x2.stride(1) != 1:
            x2 = x2.contiguous()
        n_rows = x2.shape[0]
        out = torch.empty((n_rows, d_size), device=x.device, dtype=x.dtype)
        inv_rms = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = min(1024, triton.next_power_of_2(d_size))
        if n_rows > 0:
            _unweighted_rmsnorm_fwd_kernel[(n_rows,)](
                x2,
                out,
                inv_rms,
                x2.stride(0),
                out.stride(0),
                d_size=d_size,
                eps=eps,
                block_d=block_d,
                num_warps=4 if block_d >= 256 else 2,
            )
        ctx.save_for_backward(x2, inv_rms)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2, inv_rms = ctx.saved_tensors
        n_rows, d_size = x2.shape
        do2 = grad_out.reshape(n_rows, d_size)
        if do2.stride(1) != 1:
            do2 = do2.contiguous()
        dx = torch.empty((n_rows, d_size), device=x2.device, dtype=x2.dtype)
        block_d = min(1024, triton.next_power_of_2(d_size))
        if n_rows > 0:
            _unweighted_rmsnorm_bwd_kernel[(n_rows,)](
                x2,
                do2,
                inv_rms,
                dx,
                x2.stride(0),
                do2.stride(0),
                dx.stride(0),
                d_size=d_size,
                block_d=block_d,
                num_warps=4 if block_d >= 256 else 2,
            )
        return dx.view(ctx.orig_shape), None


def inkling2_unweighted_rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _UnweightedRMSNormFn.apply(x, float(eps))


# ---------------------------------------------------------------------------
# 2. MessageGate: dual unweighted RMSNorm + concat + cast, and gate mix
# ---------------------------------------------------------------------------


@triton.jit
def _dual_rmsnorm_cat_fwd_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    ir_h_ptr,
    ir_m_ptr,
    stride_h,
    stride_m,
    stride_o,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    block_h: tl.constexpr,
):
    row = tl.program_id(0)
    h_base = h_ptr + row * stride_h
    m_base = m_ptr + row * stride_m
    o_base = out_ptr + row * stride_o

    ss_h = 0.0
    ss_m = 0.0
    for h0 in range(0, hidden_size, block_h):
        offs = h0 + tl.arange(0, block_h)
        mask = offs < hidden_size
        hv = tl.load(h_base + offs, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_base + offs, mask=mask, other=0.0).to(tl.float32)
        ss_h += tl.sum(hv * hv, axis=0)
        ss_m += tl.sum(mv * mv, axis=0)

    ir_h = 1.0 / tl.sqrt(ss_h / hidden_size + eps)
    ir_m = 1.0 / tl.sqrt(ss_m / hidden_size + eps)
    tl.store(ir_h_ptr + row, ir_h)
    tl.store(ir_m_ptr + row, ir_m)

    for h0 in range(0, hidden_size, block_h):
        offs = h0 + tl.arange(0, block_h)
        mask = offs < hidden_size
        hv = tl.load(h_base + offs, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_base + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(o_base + offs, hv * ir_h, mask=mask)
        tl.store(o_base + hidden_size + offs, mv * ir_m, mask=mask)


@triton.jit
def _dual_rmsnorm_cat_bwd_kernel(
    h_ptr,
    m_ptr,
    dout_ptr,
    ir_h_ptr,
    ir_m_ptr,
    dh_ptr,
    dm_ptr,
    stride_h,
    stride_m,
    stride_do,
    stride_dh,
    stride_dm,
    hidden_size: tl.constexpr,
    block_h: tl.constexpr,
    accumulate: tl.constexpr = False,
):
    row = tl.program_id(0)
    h_base = h_ptr + row * stride_h
    m_base = m_ptr + row * stride_m
    do_base = dout_ptr + row * stride_do
    dh_base = dh_ptr + row * stride_dh
    dm_base = dm_ptr + row * stride_dm

    ir_h = tl.load(ir_h_ptr + row)
    ir_m = tl.load(ir_m_ptr + row)

    dot_h = 0.0
    dot_m = 0.0
    for h0 in range(0, hidden_size, block_h):
        offs = h0 + tl.arange(0, block_h)
        mask = offs < hidden_size
        hv = tl.load(h_base + offs, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy_h = tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy_m = tl.load(do_base + hidden_size + offs, mask=mask, other=0.0).to(tl.float32)
        dot_h += tl.sum(dy_h * (hv * ir_h), axis=0)
        dot_m += tl.sum(dy_m * (mv * ir_m), axis=0)

    c_h = dot_h / hidden_size
    c_m = dot_m / hidden_size

    for h0 in range(0, hidden_size, block_h):
        offs = h0 + tl.arange(0, block_h)
        mask = offs < hidden_size
        hv = tl.load(h_base + offs, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy_h = tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy_m = tl.load(do_base + hidden_size + offs, mask=mask, other=0.0).to(tl.float32)
        dh_v = ir_h * (dy_h - (hv * ir_h) * c_h)
        dm_v = ir_m * (dy_m - (mv * ir_m) * c_m)
        if accumulate:
            dh_v = dh_v + tl.load(dh_base + offs, mask=mask, other=0.0).to(tl.float32)
            dm_v = dm_v + tl.load(dm_base + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dh_base + offs, dh_v, mask=mask)
        tl.store(dm_base + offs, dm_v, mask=mask)


class _DualRMSNormCatFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, m: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        lead_shape = h.shape[:-1]
        hidden_size = h.shape[-1]
        h2 = h.reshape(-1, hidden_size)
        if h2.stride(1) != 1:
            h2 = h2.contiguous()
        m2 = m.reshape(-1, hidden_size)
        if m2.stride(1) != 1:
            m2 = m2.contiguous()
        n_rows = h2.shape[0]
        out = torch.empty((n_rows, 2 * hidden_size), device=h.device, dtype=out_dtype)
        ir_h = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        ir_m = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        block_h = min(1024, triton.next_power_of_2(hidden_size))
        if n_rows > 0:
            _dual_rmsnorm_cat_fwd_kernel[(n_rows,)](
                h2,
                m2,
                out,
                ir_h,
                ir_m,
                h2.stride(0),
                m2.stride(0),
                out.stride(0),
                hidden_size=hidden_size,
                eps=eps,
                block_h=block_h,
                num_warps=4,
            )
        ctx.save_for_backward(h2, m2, ir_h, ir_m)
        ctx.lead_shape = lead_shape
        return out.view(*lead_shape, 2 * hidden_size)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h2, m2, ir_h, ir_m = ctx.saved_tensors
        n_rows, hidden_size = h2.shape
        do2 = grad_out.reshape(n_rows, 2 * hidden_size)
        if do2.stride(1) != 1:
            do2 = do2.contiguous()
        dh = torch.empty((n_rows, hidden_size), device=h2.device, dtype=h2.dtype)
        dm = torch.empty((n_rows, hidden_size), device=m2.device, dtype=m2.dtype)
        block_h = min(1024, triton.next_power_of_2(hidden_size))
        if n_rows > 0:
            _dual_rmsnorm_cat_bwd_kernel[(n_rows,)](
                h2,
                m2,
                do2,
                ir_h,
                ir_m,
                dh,
                dm,
                h2.stride(0),
                m2.stride(0),
                do2.stride(0),
                dh.stride(0),
                dm.stride(0),
                hidden_size=hidden_size,
                block_h=block_h,
                num_warps=4,
            )
        return dh.view(*ctx.lead_shape, hidden_size), dm.view(*ctx.lead_shape, hidden_size), None, None


def inkling2_dual_rmsnorm_cat(
    h: torch.Tensor, m: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    return _DualRMSNormCatFn.apply(h, m, float(eps), out_dtype)


@triton.jit
def _message_gate_mix_fwd_kernel(
    h_ptr,
    m_ptr,
    f_ptr,
    g_ptr,
    out_ptr,
    stride_h,
    stride_m,
    stride_f,
    stride_g,
    stride_o,
    n_cols: tl.constexpr,
    block_c: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * block_c + tl.arange(0, block_c)
    mask = offs < n_cols

    hv = tl.load(h_ptr + row * stride_h + offs, mask=mask, other=0.0).to(tl.float32)
    mv = tl.load(m_ptr + row * stride_m + offs, mask=mask, other=0.0).to(tl.float32)
    fv = tl.extra.cuda.libdevice.tanh(tl.load(f_ptr + row * stride_f + offs, mask=mask, other=0.0).to(tl.float32))
    gv = tl.extra.cuda.libdevice.tanh(tl.load(g_ptr + row * stride_g + offs, mask=mask, other=0.0).to(tl.float32))
    out = (1.0 - fv) * hv + gv * mv
    tl.store(out_ptr + row * stride_o + offs, out, mask=mask)


@triton.jit
def _message_gate_mix_bwd_kernel(
    dout_ptr,
    h_ptr,
    m_ptr,
    f_ptr,
    g_ptr,
    dh_ptr,
    dm_ptr,
    df_ptr,
    dg_ptr,
    stride_do,
    stride_h,
    stride_m,
    stride_f,
    stride_g,
    stride_dh,
    stride_dm,
    stride_df,
    stride_dg,
    n_cols: tl.constexpr,
    block_c: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * block_c + tl.arange(0, block_c)
    mask = offs < n_cols

    dy = tl.load(dout_ptr + row * stride_do + offs, mask=mask, other=0.0).to(tl.float32)
    hv = tl.load(h_ptr + row * stride_h + offs, mask=mask, other=0.0).to(tl.float32)
    mv = tl.load(m_ptr + row * stride_m + offs, mask=mask, other=0.0).to(tl.float32)
    fv = tl.extra.cuda.libdevice.tanh(tl.load(f_ptr + row * stride_f + offs, mask=mask, other=0.0).to(tl.float32))
    gv = tl.extra.cuda.libdevice.tanh(tl.load(g_ptr + row * stride_g + offs, mask=mask, other=0.0).to(tl.float32))

    tl.store(dh_ptr + row * stride_dh + offs, dy * (1.0 - fv), mask=mask)
    tl.store(dm_ptr + row * stride_dm + offs, dy * gv, mask=mask)
    tl.store(df_ptr + row * stride_df + offs, -dy * hv * (1.0 - fv * fv), mask=mask)
    tl.store(dg_ptr + row * stride_dg + offs, dy * mv * (1.0 - gv * gv), mask=mask)


class _MessageGateMixFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, h: torch.Tensor, m: torch.Tensor, f_raw: torch.Tensor, g_raw: torch.Tensor
    ) -> torch.Tensor:
        orig_shape = h.shape
        n_cols = orig_shape[-1]
        h2 = h.reshape(-1, n_cols)
        if h2.stride(1) != 1:
            h2 = h2.contiguous()
        m2 = m.reshape(-1, n_cols)
        if m2.stride(1) != 1:
            m2 = m2.contiguous()
        f2 = f_raw.reshape(-1, n_cols)
        if f2.stride(1) != 1:
            f2 = f2.contiguous()
        g2 = g_raw.reshape(-1, n_cols)
        if g2.stride(1) != 1:
            g2 = g2.contiguous()
        n_rows = h2.shape[0]
        out = torch.empty((n_rows, n_cols), device=h.device, dtype=torch.float32)
        block_c = 1024
        if n_rows > 0:
            grid = (n_rows, triton.cdiv(n_cols, block_c))
            _message_gate_mix_fwd_kernel[grid](
                h2,
                m2,
                f2,
                g2,
                out,
                h2.stride(0),
                m2.stride(0),
                f2.stride(0),
                g2.stride(0),
                out.stride(0),
                n_cols=n_cols,
                block_c=block_c,
                num_warps=4,
            )
        ctx.save_for_backward(h2, m2, f2, g2)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h2, m2, f2, g2 = ctx.saved_tensors
        n_rows, n_cols = h2.shape
        do2 = grad_out.reshape(n_rows, n_cols)
        if do2.stride(1) != 1:
            do2 = do2.contiguous()
        dh = torch.empty((n_rows, n_cols), device=h2.device, dtype=h2.dtype)
        dm = torch.empty((n_rows, n_cols), device=m2.device, dtype=m2.dtype)
        df = torch.empty((n_rows, n_cols), device=f2.device, dtype=f2.dtype)
        dg = torch.empty((n_rows, n_cols), device=g2.device, dtype=g2.dtype)
        block_c = 1024
        if n_rows > 0:
            grid = (n_rows, triton.cdiv(n_cols, block_c))
            _message_gate_mix_bwd_kernel[grid](
                do2,
                h2,
                m2,
                f2,
                g2,
                dh,
                dm,
                df,
                dg,
                do2.stride(0),
                h2.stride(0),
                m2.stride(0),
                f2.stride(0),
                g2.stride(0),
                dh.stride(0),
                dm.stride(0),
                df.stride(0),
                dg.stride(0),
                n_cols=n_cols,
                block_c=block_c,
                num_warps=4,
            )
        return (
            dh.view(ctx.orig_shape),
            dm.view(ctx.orig_shape),
            df.view(ctx.orig_shape),
            dg.view(ctx.orig_shape),
        )


def inkling2_message_gate_mix(
    h: torch.Tensor, m: torch.Tensor, f_raw: torch.Tensor, g_raw: torch.Tensor
) -> torch.Tensor:
    return _MessageGateMixFn.apply(h, m, f_raw, g_raw)


class _FusedFrozenMessageGateFn(torch.autograd.Function):
    """Single-autograd-node fused ``MessageGate`` when ``down_proj``, ``forget_gate_proj``, and ``message_gate_proj``
    are frozen (with or without biases, fp32 or bf16/fp16 weights). Saves only the rank-64 ``gate_h``
    (0.25 MiB/1k tok) instead of ``gate_in`` + ``forget_raw`` + ``message_raw`` (~27 MiB/1k tok per gate =
    ~107 MiB/1k tok saved per looped layer), eliminates ``chunk`` backward ``torch.cat`` copies, and fuses
    ``dh``/``dm`` accumulation directly into the norm backward kernel."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        m: torch.Tensor,
        w_down: torch.Tensor,
        b_down: torch.Tensor | None,
        w_fm: torch.Tensor,
        b_fm: torch.Tensor | None,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = h.shape
        hidden_size = orig_shape[-1]
        h2 = h.reshape(-1, hidden_size)
        if h2.stride(1) != 1:
            h2 = h2.contiguous()
        m2 = m.reshape(-1, hidden_size)
        if m2.stride(1) != 1:
            m2 = m2.contiguous()
        n_rows = h2.shape[0]
        down_dtype = w_down.dtype
        fm_dtype = w_fm.dtype

        gate_in = torch.empty((n_rows, 2 * hidden_size), device=h.device, dtype=down_dtype)
        ir_h = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        ir_m = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        block_h = min(1024, triton.next_power_of_2(hidden_size))
        if n_rows > 0:
            _dual_rmsnorm_cat_fwd_kernel[(n_rows,)](
                h2,
                m2,
                gate_in,
                ir_h,
                ir_m,
                h2.stride(0),
                m2.stride(0),
                gate_in.stride(0),
                hidden_size=hidden_size,
                eps=eps,
                block_h=block_h,
                num_warps=4,
            )

        gate_h_raw = torch.nn.functional.linear(gate_in, w_down, b_down)
        del gate_in
        gate_h = gate_h_raw.to(fm_dtype) if gate_h_raw.dtype != fm_dtype else gate_h_raw

        fm = torch.nn.functional.linear(gate_h, w_fm, b_fm)
        out = torch.empty((n_rows, hidden_size), device=h.device, dtype=torch.float32)
        block_c = 1024
        if n_rows > 0:
            grid = (n_rows, triton.cdiv(hidden_size, block_c))
            _message_gate_mix_fwd_kernel[grid](
                h2,
                m2,
                fm[:, :hidden_size],
                fm[:, hidden_size:],
                out,
                h2.stride(0),
                m2.stride(0),
                fm.stride(0),
                fm.stride(0),
                out.stride(0),
                n_cols=hidden_size,
                block_c=block_c,
                num_warps=4,
            )
        del fm

        ctx.save_for_backward(h2, m2, gate_h, ir_h, ir_m, w_down, w_fm, b_fm)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h2, m2, gate_h, ir_h, ir_m, w_down, w_fm, b_fm = ctx.saved_tensors
        n_rows, hidden_size = h2.shape
        fm_dtype = w_fm.dtype
        do2 = grad_out.reshape(n_rows, hidden_size)
        if do2.stride(1) != 1:
            do2 = do2.contiguous()

        fm = torch.nn.functional.linear(gate_h, w_fm, b_fm)
        dh = torch.empty((n_rows, hidden_size), device=h2.device, dtype=h2.dtype)
        dm = torch.empty((n_rows, hidden_size), device=m2.device, dtype=m2.dtype)
        dfm = torch.empty((n_rows, 2 * hidden_size), device=h2.device, dtype=fm_dtype)
        block_c = 1024
        if n_rows > 0:
            grid = (n_rows, triton.cdiv(hidden_size, block_c))
            _message_gate_mix_bwd_kernel[grid](
                do2,
                h2,
                m2,
                fm[:, :hidden_size],
                fm[:, hidden_size:],
                dh,
                dm,
                dfm[:, :hidden_size],
                dfm[:, hidden_size:],
                do2.stride(0),
                h2.stride(0),
                m2.stride(0),
                fm.stride(0),
                fm.stride(0),
                dh.stride(0),
                dm.stride(0),
                dfm.stride(0),
                dfm.stride(0),
                n_cols=hidden_size,
                block_c=block_c,
                num_warps=4,
            )
        del fm

        d_gate_h = torch.mm(dfm, w_fm)
        del dfm
        d_gate_in = torch.mm(d_gate_h.to(w_down.dtype), w_down)
        del d_gate_h

        block_h = min(1024, triton.next_power_of_2(hidden_size))
        if n_rows > 0:
            _dual_rmsnorm_cat_bwd_kernel[(n_rows,)](
                h2,
                m2,
                d_gate_in,
                ir_h,
                ir_m,
                dh,
                dm,
                h2.stride(0),
                m2.stride(0),
                d_gate_in.stride(0),
                dh.stride(0),
                dm.stride(0),
                hidden_size=hidden_size,
                block_h=block_h,
                accumulate=True,
                num_warps=4,
            )
        return dh.view(ctx.orig_shape), dm.view(ctx.orig_shape), None, None, None, None, None


def inkling2_fused_message_gate(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    b_down: torch.Tensor | None,
    w_fm: torch.Tensor,
    b_fm: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    return _FusedFrozenMessageGateFn.apply(h, m, w_down, b_down, w_fm, b_fm, float(eps))


# ---------------------------------------------------------------------------
# 3. GatedOutputProjection: (attn_output.float() * sigmoid(gate_logits.float())).to(dtype)
# ---------------------------------------------------------------------------


@triton.jit
def _sigmoid_gate_mul_fwd_kernel(
    x_ptr,
    g_ptr,
    out_ptr,
    stride_x,
    stride_g,
    stride_o,
    n_cols: tl.constexpr,
    block_c: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * block_c + tl.arange(0, block_c)
    mask = offs < n_cols

    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * stride_g + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_o + offs, x * tl.sigmoid(g), mask=mask)


@triton.jit
def _sigmoid_gate_mul_bwd_kernel(
    dout_ptr,
    x_ptr,
    g_ptr,
    dx_ptr,
    dg_ptr,
    stride_do,
    stride_x,
    stride_g,
    stride_dx,
    stride_dg,
    n_cols: tl.constexpr,
    block_c: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * block_c + tl.arange(0, block_c)
    mask = offs < n_cols

    dy = tl.load(dout_ptr + row * stride_do + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * stride_g + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    tl.store(dx_ptr + row * stride_dx + offs, dy * sig, mask=mask)
    tl.store(dg_ptr + row * stride_dg + offs, dy * x * sig * (1.0 - sig), mask=mask)


class _SigmoidGateMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        n_cols = orig_shape[-1]
        x2 = x.reshape(-1, n_cols)
        if x2.stride(1) != 1:
            x2 = x2.contiguous()
        g2 = gate_logits.reshape(-1, n_cols)
        if g2.stride(1) != 1:
            g2 = g2.contiguous()
        n_rows = x2.shape[0]
        out = torch.empty((n_rows, n_cols), device=x.device, dtype=x.dtype)
        block_c = 1024
        if n_rows > 0:
            grid = (n_rows, triton.cdiv(n_cols, block_c))
            _sigmoid_gate_mul_fwd_kernel[grid](
                x2, g2, out, x2.stride(0), g2.stride(0), out.stride(0), n_cols=n_cols, block_c=block_c, num_warps=4
            )
        ctx.save_for_backward(x2, g2)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2, g2 = ctx.saved_tensors
        n_rows, n_cols = x2.shape
        do2 = grad_out.reshape(n_rows, n_cols)
        if do2.stride(1) != 1:
            do2 = do2.contiguous()
        dx = torch.empty((n_rows, n_cols), device=x2.device, dtype=x2.dtype)
        dg = torch.empty((n_rows, n_cols), device=g2.device, dtype=g2.dtype)
        block_c = 1024
        if n_rows > 0:
            grid = (n_rows, triton.cdiv(n_cols, block_c))
            _sigmoid_gate_mul_bwd_kernel[grid](
                do2,
                x2,
                g2,
                dx,
                dg,
                do2.stride(0),
                x2.stride(0),
                g2.stride(0),
                dx.stride(0),
                dg.stride(0),
                n_cols=n_cols,
                block_c=block_c,
                num_warps=4,
            )
        return dx.view(ctx.orig_shape), dg.view(ctx.orig_shape)


def inkling2_sigmoid_gate_mul(x: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    return _SigmoidGateMulFn.apply(x, gate_logits)


# ---------------------------------------------------------------------------
# 4. L2Clip / ScaledL2Clip / LogScaledL2Clip
# ---------------------------------------------------------------------------


@triton.jit
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    tau_ptr,
    out_ptr,
    norm_ptr,
    stride_xt,
    stride_xh,
    stride_sh,
    stride_ot,
    stride_oh,
    n_heads: tl.constexpr,
    head_dim: tl.constexpr,
    threshold: tl.constexpr,
    has_scale: tl.constexpr,
    has_tau: tl.constexpr,
    out_dtype: tl.constexpr,
    block_d: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid // n_heads
    h = pid % n_heads
    offs = tl.arange(0, block_d)
    mask = offs < head_dim

    x = tl.load(x_ptr + t * stride_xt + h * stride_xh + offs, mask=mask, other=0.0).to(tl.float32)
    if has_scale:
        s = tl.load(scale_ptr + h * stride_sh + offs, mask=mask, other=0.0).to(tl.float32)
        v = x * s
    else:
        v = x

    norm = tl.sqrt(tl.sum(v * v, axis=0))
    tl.store(norm_ptr + pid, norm)
    c = tl.minimum(threshold / (norm + 1e-6), 1.0)
    y = v * c
    if has_tau:
        tau = tl.load(tau_ptr + t).to(tl.float32)
        # Match upstream's bf16/fp16 cast between l2_clip and log_scale.
        y = y.to(out_dtype).to(tl.float32) * tau
    tl.store(out_ptr + t * stride_ot + h * stride_oh + offs, y.to(out_dtype), mask=mask)


@triton.jit
def _l2_clip_bwd_kernel(
    dout_ptr,
    x_ptr,
    scale_ptr,
    tau_ptr,
    norm_ptr,
    dx_ptr,
    dv_out_ptr,
    stride_dot,
    stride_doh,
    stride_xt,
    stride_xh,
    stride_sh,
    stride_dxt,
    stride_dxh,
    stride_dvt,
    stride_dvh,
    n_heads: tl.constexpr,
    head_dim: tl.constexpr,
    threshold: tl.constexpr,
    has_scale: tl.constexpr,
    has_tau: tl.constexpr,
    save_dv: tl.constexpr,
    block_d: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid // n_heads
    h = pid % n_heads
    offs = tl.arange(0, block_d)
    mask = offs < head_dim

    dy = tl.load(dout_ptr + t * stride_dot + h * stride_doh + offs, mask=mask, other=0.0).to(tl.float32)
    if has_tau:
        tau = tl.load(tau_ptr + t).to(tl.float32)
        dy = dy * tau

    x = tl.load(x_ptr + t * stride_xt + h * stride_xh + offs, mask=mask, other=0.0).to(tl.float32)
    if has_scale:
        s = tl.load(scale_ptr + h * stride_sh + offs, mask=mask, other=0.0).to(tl.float32)
        v = x * s
    else:
        v = x

    norm = tl.load(norm_ptr + pid)
    denom = norm + 1e-6
    c = threshold / denom
    dot = tl.sum(dy * v, axis=0)
    clipped_dv = c * (dy - (dot / tl.maximum(denom * norm, 1e-12)) * v)
    dv = tl.where(c < 1.0, clipped_dv, dy)

    if has_scale:
        tl.store(dx_ptr + t * stride_dxt + h * stride_dxh + offs, dv * s, mask=mask)
        if save_dv:
            tl.store(dv_out_ptr + t * stride_dvt + h * stride_dvh + offs, dv * x, mask=mask)
    else:
        tl.store(dx_ptr + t * stride_dxt + h * stride_dxh + offs, dv, mask=mask)


def _triton_dtype(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return tl.bfloat16
    if dtype == torch.float16:
        return tl.float16
    if dtype == torch.float32:
        return tl.float32
    raise ValueError(f"Unsupported dtype {dtype}")


class _L2ClipFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        threshold: float,
        scale: torch.Tensor | None,
        tau: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        n_heads, head_dim = orig_shape[-2], orig_shape[-1]
        x3 = x.reshape(-1, n_heads, head_dim)
        if x3.stride(-1) != 1:
            x3 = x3.contiguous()
        n_tokens = x3.shape[0]
        out = torch.empty((n_tokens, n_heads, head_dim), device=x.device, dtype=x.dtype)
        norms = torch.empty((n_tokens * n_heads,), device=x.device, dtype=torch.float32)

        has_scale = scale is not None
        scale_t = scale.contiguous() if has_scale else x3
        stride_sh = scale_t.stride(0) if has_scale else 0

        has_tau = tau is not None
        tau_t = tau.expand(orig_shape[:-2]).reshape(n_tokens).contiguous() if has_tau else norms

        block_d = triton.next_power_of_2(head_dim)
        if n_tokens > 0:
            _l2_clip_fwd_kernel[(n_tokens * n_heads,)](
                x3,
                scale_t,
                tau_t,
                out,
                norms,
                x3.stride(0),
                x3.stride(1),
                stride_sh,
                out.stride(0),
                out.stride(1),
                n_heads=n_heads,
                head_dim=head_dim,
                threshold=threshold,
                has_scale=has_scale,
                has_tau=has_tau,
                out_dtype=_triton_dtype(x.dtype),
                block_d=block_d,
                num_warps=2 if block_d <= 128 else 4,
            )
        ctx.save_for_backward(x3, scale_t if has_scale else None, tau_t if has_tau else None, norms)
        ctx.orig_shape = orig_shape
        ctx.threshold = threshold
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x3, scale_t, tau_t, norms = ctx.saved_tensors
        n_tokens, n_heads, head_dim = x3.shape
        do3 = grad_out.reshape(n_tokens, n_heads, head_dim)
        if do3.stride(-1) != 1:
            do3 = do3.contiguous()
        dx = torch.empty((n_tokens, n_heads, head_dim), device=x3.device, dtype=x3.dtype)

        has_scale = scale_t is not None
        need_ds = has_scale and bool(ctx.needs_input_grad[2])
        has_tau = tau_t is not None

        if need_ds:
            ds_buf = torch.empty((n_tokens, n_heads, head_dim), device=x3.device, dtype=torch.float32)
            stride_dvt, stride_dvh = ds_buf.stride(0), ds_buf.stride(1)
        else:
            ds_buf = dx
            stride_dvt, stride_dvh = 0, 0

        block_d = triton.next_power_of_2(head_dim)
        if n_tokens > 0:
            _l2_clip_bwd_kernel[(n_tokens * n_heads,)](
                do3,
                x3,
                scale_t if has_scale else x3,
                tau_t if has_tau else norms,
                norms,
                dx,
                ds_buf,
                do3.stride(0),
                do3.stride(1),
                x3.stride(0),
                x3.stride(1),
                scale_t.stride(0) if has_scale else 0,
                dx.stride(0),
                dx.stride(1),
                stride_dvt,
                stride_dvh,
                n_heads=n_heads,
                head_dim=head_dim,
                threshold=ctx.threshold,
                has_scale=has_scale,
                has_tau=has_tau,
                save_dv=need_ds,
                block_d=block_d,
                num_warps=2 if block_d <= 128 else 4,
            )

        ds = ds_buf.sum(dim=0).to(scale_t.dtype) if need_ds else None
        return dx.view(ctx.orig_shape), None, ds, None


def inkling2_l2_clip(
    x: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None = None,
    tau: torch.Tensor | None = None,
) -> torch.Tensor:
    return _L2ClipFn.apply(x, float(threshold), scale, tau)


# ---------------------------------------------------------------------------
# 5. ShortConvolution & DynamicShortConvolution directly in [B, S, H] layout
# ---------------------------------------------------------------------------


@triton.jit
def _short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    pos_ptr,
    mask_ptr,
    out_ptr,
    stride_xb,
    stride_xs,
    stride_wh,
    stride_wk,
    stride_pb,
    stride_ps,
    stride_mb,
    stride_ms,
    stride_ob,
    stride_os,
    seq_len,
    hidden_size: tl.constexpr,
    k_size: tl.constexpr,
    scale_inv: tl.constexpr,
    has_pos: tl.constexpr,
    has_mask: tl.constexpr,
    block_h: tl.constexpr,
):
    bs = tl.program_id(0)
    h_blk = tl.program_id(1)
    b = bs // seq_len
    s = bs % seq_len
    offs = h_blk * block_h + tl.arange(0, block_h)
    h_mask = offs < hidden_size

    x_b = x_ptr + b * stride_xb
    x0 = tl.load(x_b + s * stride_xs + offs, mask=h_mask, other=0.0).to(tl.float32)

    pos_s = tl.load(pos_ptr + b * stride_pb + s * stride_ps) if has_pos else s
    acc = tl.zeros((block_h,), dtype=tl.float32)

    for lag in tl.static_range(k_size):
        t_src = s - lag
        t_safe = tl.maximum(t_src, 0)
        valid = t_src >= 0
        if has_pos:
            valid = valid & (pos_s >= lag)
        if has_mask:
            valid = valid & (tl.load(mask_ptr + b * stride_mb + t_safe * stride_ms) != 0)
        w = tl.load(w_ptr + offs * stride_wh + (k_size - 1 - lag) * stride_wk, mask=h_mask, other=0.0).to(tl.float32)
        if lag == 0:
            xv = tl.where(valid, x0, 0.0)
        else:
            xv = tl.load(x_b + t_safe * stride_xs + offs, mask=h_mask & valid, other=0.0).to(tl.float32)
        acc += w * xv

    tl.store(out_ptr + b * stride_ob + s * stride_os + offs, (acc + x0) * scale_inv, mask=h_mask)


@triton.jit
def _short_conv_bwd_dx_kernel(
    dout_ptr,
    w_ptr,
    pos_ptr,
    mask_ptr,
    dx_ptr,
    stride_dob,
    stride_dos,
    stride_wh,
    stride_wk,
    stride_pb,
    stride_ps,
    stride_mb,
    stride_ms,
    stride_dxb,
    stride_dxs,
    seq_len,
    hidden_size: tl.constexpr,
    k_size: tl.constexpr,
    scale_inv: tl.constexpr,
    has_pos: tl.constexpr,
    has_mask: tl.constexpr,
    block_h: tl.constexpr,
):
    bs = tl.program_id(0)
    h_blk = tl.program_id(1)
    b = bs // seq_len
    s = bs % seq_len
    offs = h_blk * block_h + tl.arange(0, block_h)
    h_mask = offs < hidden_size

    do_b = dout_ptr + b * stride_dob
    dy0 = tl.load(do_b + s * stride_dos + offs, mask=h_mask, other=0.0).to(tl.float32)
    dx = dy0 * scale_inv

    conv_grad = tl.zeros((block_h,), dtype=tl.float32)
    for lag in tl.static_range(k_size):
        t_dst = s + lag
        t_safe = tl.minimum(t_dst, seq_len - 1)
        valid = t_dst < seq_len
        if has_pos:
            valid = valid & (tl.load(pos_ptr + b * stride_pb + t_safe * stride_ps) >= lag)
        w = tl.load(w_ptr + offs * stride_wh + (k_size - 1 - lag) * stride_wk, mask=h_mask, other=0.0).to(tl.float32)
        if lag == 0:
            dy = tl.where(valid, dy0, 0.0)
        else:
            dy = tl.load(do_b + t_safe * stride_dos + offs, mask=h_mask & valid, other=0.0).to(tl.float32)
        conv_grad += w * dy

    if has_mask:
        src_valid = tl.load(mask_ptr + b * stride_mb + s * stride_ms) != 0
        dx = dx + tl.where(src_valid, conv_grad * scale_inv, 0.0)
    else:
        dx = dx + conv_grad * scale_inv

    tl.store(dx_ptr + b * stride_dxb + s * stride_dxs + offs, dx, mask=h_mask)


@triton.jit
def _short_conv_bwd_dw_kernel(
    x_ptr,
    dout_ptr,
    pos_ptr,
    mask_ptr,
    dw_partial_ptr,
    stride_xb,
    stride_xs,
    stride_dob,
    stride_dos,
    stride_pb,
    stride_ps,
    stride_mb,
    stride_ms,
    batch_size,
    seq_len,
    hidden_size: tl.constexpr,
    k_size: tl.constexpr,
    scale_inv: tl.constexpr,
    has_pos: tl.constexpr,
    has_mask: tl.constexpr,
    n_chunks,
    block_h: tl.constexpr,
):
    chunk_id = tl.program_id(0)
    h_blk = tl.program_id(1)
    offs = h_blk * block_h + tl.arange(0, block_h)
    h_mask = offs < hidden_size

    total = batch_size * seq_len
    chunk_size = (total + n_chunks - 1) // n_chunks
    start = chunk_id * chunk_size
    end = tl.minimum(total, start + chunk_size)

    for lag in tl.static_range(k_size):
        acc = tl.zeros((block_h,), dtype=tl.float32)
        for idx in range(start, end):
            b = idx // seq_len
            s = idx % seq_len
            t_src = s - lag
            t_safe = tl.maximum(t_src, 0)
            valid = t_src >= 0
            if has_pos:
                valid = valid & (tl.load(pos_ptr + b * stride_pb + s * stride_ps) >= lag)
            if has_mask:
                valid = valid & (tl.load(mask_ptr + b * stride_mb + t_safe * stride_ms) != 0)
            dy = tl.load(dout_ptr + b * stride_dob + s * stride_dos + offs, mask=h_mask & valid, other=0.0).to(
                tl.float32
            )
            xv = tl.load(x_ptr + b * stride_xb + t_safe * stride_xs + offs, mask=h_mask & valid, other=0.0).to(
                tl.float32
            )
            acc += dy * xv
        tl.store(
            dw_partial_ptr + (chunk_id * hidden_size + offs) * k_size + (k_size - 1 - lag),
            acc * scale_inv,
            mask=h_mask,
        )


class _ShortConvFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        position_ids: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        w_c = weight.contiguous()
        batch, seq_len, hidden_size = x_c.shape
        k_size = w_c.shape[-1]
        scale_inv = 1.0 / math.sqrt(k_size + 1)

        out = torch.empty((batch, seq_len, hidden_size), device=x_c.device, dtype=x_c.dtype)

        has_pos = position_ids is not None
        pos_t = position_ids.expand(batch, seq_len).contiguous() if has_pos else x_c
        stride_pb, stride_ps = (pos_t.stride(0), pos_t.stride(1)) if has_pos else (0, 0)

        has_mask = conv_mask is not None
        mask_t = conv_mask.to(dtype=torch.int8).contiguous() if has_mask else x_c
        stride_mb, stride_ms = (mask_t.stride(0), mask_t.stride(1)) if has_mask else (0, 0)

        block_h = 256
        if batch * seq_len > 0:
            grid = (batch * seq_len, triton.cdiv(hidden_size, block_h))
            _short_conv_fwd_kernel[grid](
                x_c,
                w_c,
                pos_t,
                mask_t,
                out,
                x_c.stride(0),
                x_c.stride(1),
                w_c.stride(0),
                w_c.stride(1),
                stride_pb,
                stride_ps,
                stride_mb,
                stride_ms,
                out.stride(0),
                out.stride(1),
                seq_len=seq_len,
                hidden_size=hidden_size,
                k_size=k_size,
                scale_inv=scale_inv,
                has_pos=has_pos,
                has_mask=has_mask,
                block_h=block_h,
                num_warps=4,
            )

        ctx.save_for_backward(
            x_c if weight.requires_grad else None,
            w_c,
            pos_t if has_pos else None,
            mask_t if has_mask else None,
        )
        ctx.shape = (batch, seq_len, hidden_size)
        ctx.x_dtype = x_c.dtype
        ctx.w_dtype = weight.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_c, pos_t, mask_t = ctx.saved_tensors
        batch, seq_len, hidden_size = ctx.shape
        k_size = w_c.shape[-1]
        scale_inv = 1.0 / math.sqrt(k_size + 1)

        do_c = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        dx = torch.empty((batch, seq_len, hidden_size), device=do_c.device, dtype=ctx.x_dtype)

        has_pos = pos_t is not None
        has_mask = mask_t is not None
        stride_pb, stride_ps = (pos_t.stride(0), pos_t.stride(1)) if has_pos else (0, 0)
        stride_mb, stride_ms = (mask_t.stride(0), mask_t.stride(1)) if has_mask else (0, 0)

        block_h = 256
        if batch * seq_len > 0:
            grid = (batch * seq_len, triton.cdiv(hidden_size, block_h))
            _short_conv_bwd_dx_kernel[grid](
                do_c,
                w_c,
                pos_t if has_pos else do_c,
                mask_t if has_mask else do_c,
                dx,
                do_c.stride(0),
                do_c.stride(1),
                w_c.stride(0),
                w_c.stride(1),
                stride_pb,
                stride_ps,
                stride_mb,
                stride_ms,
                dx.stride(0),
                dx.stride(1),
                seq_len=seq_len,
                hidden_size=hidden_size,
                k_size=k_size,
                scale_inv=scale_inv,
                has_pos=has_pos,
                has_mask=has_mask,
                block_h=block_h,
                num_warps=4,
            )

        dw = None
        if ctx.needs_input_grad[1] and x_c is not None:
            total = batch * seq_len
            if total > 0:
                n_chunks = min(_REDUCE_CHUNKS, total)
                dw_partial = torch.empty((n_chunks, hidden_size, k_size), device=do_c.device, dtype=torch.float32)
                _short_conv_bwd_dw_kernel[(n_chunks, triton.cdiv(hidden_size, block_h))](
                    x_c,
                    do_c,
                    pos_t if has_pos else do_c,
                    mask_t if has_mask else do_c,
                    dw_partial,
                    x_c.stride(0),
                    x_c.stride(1),
                    do_c.stride(0),
                    do_c.stride(1),
                    stride_pb,
                    stride_ps,
                    stride_mb,
                    stride_ms,
                    batch_size=batch,
                    seq_len=seq_len,
                    hidden_size=hidden_size,
                    k_size=k_size,
                    scale_inv=scale_inv,
                    has_pos=has_pos,
                    has_mask=has_mask,
                    n_chunks=n_chunks,
                    block_h=block_h,
                    num_warps=4,
                )
                dw = dw_partial.sum(dim=0).to(ctx.w_dtype)
            else:
                dw = torch.zeros_like(w_c, dtype=ctx.w_dtype)

        return dx, dw, None, None


def inkling2_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    return _ShortConvFn.apply(x, weight, position_ids, conv_mask)


@triton.jit
def _dyn_short_conv_fwd_kernel(
    x_ptr,
    sw_ptr,
    dw_ptr,
    pos_ptr,
    mask_ptr,
    out_ptr,
    stride_xb,
    stride_xs,
    stride_swk,
    stride_dwb,
    stride_dws,
    stride_dwh,
    stride_pb,
    stride_ps,
    stride_mb,
    stride_ms,
    stride_ob,
    stride_os,
    seq_len,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    k_size: tl.constexpr,
    scale_inv: tl.constexpr,
    has_pos: tl.constexpr,
    has_mask: tl.constexpr,
    block_d: tl.constexpr,
):
    bs = tl.program_id(0)
    head = tl.program_id(1)
    b = bs // seq_len
    s = bs % seq_len
    d_offs = tl.arange(0, block_d)
    d_mask = d_offs < head_dim
    h_offs = head * head_dim + d_offs

    x_b = x_ptr + b * stride_xb
    x0 = tl.load(x_b + s * stride_xs + h_offs, mask=d_mask, other=0.0).to(tl.float32)

    pos_s = tl.load(pos_ptr + b * stride_pb + s * stride_ps) if has_pos else s
    dw_base = dw_ptr + b * stride_dwb + s * stride_dws + head * stride_dwh

    acc = tl.zeros((block_d,), dtype=tl.float32)
    for lag in tl.static_range(k_size):
        t_src = s - lag
        t_safe = tl.maximum(t_src, 0)
        valid = t_src >= 0
        if has_pos:
            valid = valid & (pos_s >= lag)
        if has_mask:
            valid = valid & (tl.load(mask_ptr + b * stride_mb + t_safe * stride_ms) != 0)
        sw = tl.load(sw_ptr + lag * stride_swk + h_offs, mask=d_mask, other=0.0).to(tl.float32)
        dw_val = tl.load(dw_base + lag).to(tl.float32)
        if lag == 0:
            xv = tl.where(valid, x0, 0.0)
        else:
            xv = tl.load(x_b + t_safe * stride_xs + h_offs, mask=d_mask & valid, other=0.0).to(tl.float32)
        acc += (sw + dw_val) * xv

    tl.store(out_ptr + b * stride_ob + s * stride_os + h_offs, (acc + x0) * scale_inv, mask=d_mask)


@triton.jit
def _dyn_short_conv_bwd_kernel(
    x_ptr,
    dout_ptr,
    sw_ptr,
    dw_ptr,
    pos_ptr,
    mask_ptr,
    dx_ptr,
    ddw_ptr,
    stride_xb,
    stride_xs,
    stride_dob,
    stride_dos,
    stride_swk,
    stride_dwb,
    stride_dws,
    stride_dwh,
    stride_pb,
    stride_ps,
    stride_mb,
    stride_ms,
    stride_dxb,
    stride_dxs,
    stride_ddwb,
    stride_ddws,
    stride_ddwh,
    seq_len,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    k_size: tl.constexpr,
    scale_inv: tl.constexpr,
    has_pos: tl.constexpr,
    has_mask: tl.constexpr,
    need_ddw: tl.constexpr,
    block_d: tl.constexpr,
):
    bs = tl.program_id(0)
    head = tl.program_id(1)
    b = bs // seq_len
    s = bs % seq_len
    d_offs = tl.arange(0, block_d)
    d_mask = d_offs < head_dim
    h_offs = head * head_dim + d_offs

    x_b = x_ptr + b * stride_xb
    do_b = dout_ptr + b * stride_dob
    dy0 = tl.load(do_b + s * stride_dos + h_offs, mask=d_mask, other=0.0).to(tl.float32)
    dx = dy0 * scale_inv

    conv_grad = tl.zeros((block_d,), dtype=tl.float32)
    for lag in tl.static_range(k_size):
        t_dst = s + lag
        t_safe = tl.minimum(t_dst, seq_len - 1)
        valid = t_dst < seq_len
        if has_pos:
            valid = valid & (tl.load(pos_ptr + b * stride_pb + t_safe * stride_ps) >= lag)
        sw = tl.load(sw_ptr + lag * stride_swk + h_offs, mask=d_mask, other=0.0).to(tl.float32)
        dw_val = tl.load(dw_ptr + b * stride_dwb + t_safe * stride_dws + head * stride_dwh + lag).to(tl.float32)
        if lag == 0:
            dy = tl.where(valid, dy0, 0.0)
        else:
            dy = tl.load(do_b + t_safe * stride_dos + h_offs, mask=d_mask & valid, other=0.0).to(tl.float32)
        conv_grad += (sw + dw_val) * dy

    if has_mask:
        src_valid = tl.load(mask_ptr + b * stride_mb + s * stride_ms) != 0
        dx = dx + tl.where(src_valid, conv_grad * scale_inv, 0.0)
    else:
        dx = dx + conv_grad * scale_inv

    tl.store(dx_ptr + b * stride_dxb + s * stride_dxs + h_offs, dx, mask=d_mask)

    if need_ddw:
        pos_s = tl.load(pos_ptr + b * stride_pb + s * stride_ps) if has_pos else s
        ddw_base = ddw_ptr + b * stride_ddwb + s * stride_ddws + head * stride_ddwh
        for lag in tl.static_range(k_size):
            t_src = s - lag
            t_safe = tl.maximum(t_src, 0)
            valid = t_src >= 0
            if has_pos:
                valid = valid & (pos_s >= lag)
            if has_mask:
                valid = valid & (tl.load(mask_ptr + b * stride_mb + t_safe * stride_ms) != 0)
            xv = tl.load(x_b + t_safe * stride_xs + h_offs, mask=d_mask & valid, other=0.0).to(tl.float32)
            val = tl.sum(dy0 * xv, axis=0) * scale_inv
            tl.store(ddw_base + lag, val)


@triton.jit
def _dyn_short_conv_bwd_dsw_kernel(
    x_ptr,
    dout_ptr,
    pos_ptr,
    mask_ptr,
    dsw_partial_ptr,
    stride_xb,
    stride_xs,
    stride_dob,
    stride_dos,
    stride_pb,
    stride_ps,
    stride_mb,
    stride_ms,
    batch_size,
    seq_len,
    hidden_size: tl.constexpr,
    k_size: tl.constexpr,
    scale_inv: tl.constexpr,
    has_pos: tl.constexpr,
    has_mask: tl.constexpr,
    n_chunks,
    block_h: tl.constexpr,
):
    chunk_id = tl.program_id(0)
    h_blk = tl.program_id(1)
    offs = h_blk * block_h + tl.arange(0, block_h)
    h_mask = offs < hidden_size

    total = batch_size * seq_len
    chunk_size = (total + n_chunks - 1) // n_chunks
    start = chunk_id * chunk_size
    end = tl.minimum(total, start + chunk_size)

    for lag in tl.static_range(k_size):
        acc = tl.zeros((block_h,), dtype=tl.float32)
        for idx in range(start, end):
            b = idx // seq_len
            s = idx % seq_len
            t_src = s - lag
            t_safe = tl.maximum(t_src, 0)
            valid = t_src >= 0
            if has_pos:
                valid = valid & (tl.load(pos_ptr + b * stride_pb + s * stride_ps) >= lag)
            if has_mask:
                valid = valid & (tl.load(mask_ptr + b * stride_mb + t_safe * stride_ms) != 0)
            dy = tl.load(dout_ptr + b * stride_dob + s * stride_dos + offs, mask=h_mask & valid, other=0.0).to(
                tl.float32
            )
            xv = tl.load(x_ptr + b * stride_xb + t_safe * stride_xs + offs, mask=h_mask & valid, other=0.0).to(
                tl.float32
            )
            acc += dy * xv
        tl.store(
            dsw_partial_ptr + (chunk_id * k_size + lag) * hidden_size + offs,
            acc * scale_inv,
            mask=h_mask,
        )


class _DynShortConvFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        static_weight: torch.Tensor,
        dyn_weights: torch.Tensor,
        position_ids: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        sw_c = static_weight.contiguous()
        dw_c = dyn_weights.contiguous()
        batch, seq_len, hidden_size = x_c.shape
        num_heads = dw_c.shape[2]
        k_size = dw_c.shape[3]
        head_dim = hidden_size // num_heads
        scale_inv = 1.0 / math.sqrt(2 * k_size + 1)

        out = torch.empty((batch, seq_len, hidden_size), device=x_c.device, dtype=x_c.dtype)

        has_pos = position_ids is not None
        pos_t = position_ids.expand(batch, seq_len).contiguous() if has_pos else x_c
        stride_pb, stride_ps = (pos_t.stride(0), pos_t.stride(1)) if has_pos else (0, 0)

        has_mask = conv_mask is not None
        mask_t = conv_mask.to(dtype=torch.int8).contiguous() if has_mask else x_c
        stride_mb, stride_ms = (mask_t.stride(0), mask_t.stride(1)) if has_mask else (0, 0)

        block_d = triton.next_power_of_2(head_dim)
        if batch * seq_len > 0:
            _dyn_short_conv_fwd_kernel[(batch * seq_len, num_heads)](
                x_c,
                sw_c,
                dw_c,
                pos_t,
                mask_t,
                out,
                x_c.stride(0),
                x_c.stride(1),
                sw_c.stride(0),
                dw_c.stride(0),
                dw_c.stride(1),
                dw_c.stride(2),
                stride_pb,
                stride_ps,
                stride_mb,
                stride_ms,
                out.stride(0),
                out.stride(1),
                seq_len=seq_len,
                num_heads=num_heads,
                head_dim=head_dim,
                k_size=k_size,
                scale_inv=scale_inv,
                has_pos=has_pos,
                has_mask=has_mask,
                block_d=block_d,
                num_warps=2 if block_d <= 128 else 4,
            )

        ctx.save_for_backward(
            x_c if (static_weight.requires_grad or dyn_weights.requires_grad) else None,
            sw_c,
            dw_c,
            pos_t if has_pos else None,
            mask_t if has_mask else None,
        )
        ctx.shape = (batch, seq_len, hidden_size, num_heads, k_size)
        ctx.x_dtype = x_c.dtype
        ctx.sw_dtype = static_weight.dtype
        ctx.dw_dtype = dyn_weights.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, sw_c, dw_c, pos_t, mask_t = ctx.saved_tensors
        batch, seq_len, hidden_size, num_heads, k_size = ctx.shape
        head_dim = hidden_size // num_heads
        scale_inv = 1.0 / math.sqrt(2 * k_size + 1)

        do_c = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        dx = torch.empty((batch, seq_len, hidden_size), device=do_c.device, dtype=ctx.x_dtype)

        need_ddw = bool(ctx.needs_input_grad[2]) and x_c is not None
        if need_ddw:
            ddw = torch.empty((batch, seq_len, num_heads, k_size), device=do_c.device, dtype=ctx.dw_dtype)
            stride_ddwb, stride_ddws, stride_ddwh = ddw.stride(0), ddw.stride(1), ddw.stride(2)
        else:
            ddw = dw_c
            stride_ddwb = stride_ddws = stride_ddwh = 0

        has_pos = pos_t is not None
        has_mask = mask_t is not None
        stride_pb, stride_ps = (pos_t.stride(0), pos_t.stride(1)) if has_pos else (0, 0)
        stride_mb, stride_ms = (mask_t.stride(0), mask_t.stride(1)) if has_mask else (0, 0)

        block_d = triton.next_power_of_2(head_dim)
        if batch * seq_len > 0:
            _dyn_short_conv_bwd_kernel[(batch * seq_len, num_heads)](
                x_c if x_c is not None else do_c,
                do_c,
                sw_c,
                dw_c,
                pos_t if has_pos else do_c,
                mask_t if has_mask else do_c,
                dx,
                ddw,
                x_c.stride(0) if x_c is not None else 0,
                x_c.stride(1) if x_c is not None else 0,
                do_c.stride(0),
                do_c.stride(1),
                sw_c.stride(0),
                dw_c.stride(0),
                dw_c.stride(1),
                dw_c.stride(2),
                stride_pb,
                stride_ps,
                stride_mb,
                stride_ms,
                dx.stride(0),
                dx.stride(1),
                stride_ddwb,
                stride_ddws,
                stride_ddwh,
                seq_len=seq_len,
                num_heads=num_heads,
                head_dim=head_dim,
                k_size=k_size,
                scale_inv=scale_inv,
                has_pos=has_pos,
                has_mask=has_mask,
                need_ddw=need_ddw,
                block_d=block_d,
                num_warps=2 if block_d <= 128 else 4,
            )

        dsw = None
        if ctx.needs_input_grad[1] and x_c is not None:
            total = batch * seq_len
            if total > 0:
                block_h = 256
                n_chunks = min(_REDUCE_CHUNKS, total)
                dsw_partial = torch.empty((n_chunks, k_size, hidden_size), device=do_c.device, dtype=torch.float32)
                _dyn_short_conv_bwd_dsw_kernel[(n_chunks, triton.cdiv(hidden_size, block_h))](
                    x_c,
                    do_c,
                    pos_t if has_pos else do_c,
                    mask_t if has_mask else do_c,
                    dsw_partial,
                    x_c.stride(0),
                    x_c.stride(1),
                    do_c.stride(0),
                    do_c.stride(1),
                    stride_pb,
                    stride_ps,
                    stride_mb,
                    stride_ms,
                    batch_size=batch,
                    seq_len=seq_len,
                    hidden_size=hidden_size,
                    k_size=k_size,
                    scale_inv=scale_inv,
                    has_pos=has_pos,
                    has_mask=has_mask,
                    n_chunks=n_chunks,
                    block_h=block_h,
                    num_warps=4,
                )
                dsw = dsw_partial.sum(dim=0).to(ctx.sw_dtype)
            else:
                dsw = torch.zeros_like(sw_c, dtype=ctx.sw_dtype)

        return dx, dsw, (ddw if need_ddw else None), None, None


def inkling2_dynamic_short_conv(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dyn_weights: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    return _DynShortConvFn.apply(x, static_weight, dyn_weights, position_ids, conv_mask)


# ---------------------------------------------------------------------------
# 6. Fused RMSNorm + cast to weight dtype (eliminates fp32->bf16 copies after norms)
# ---------------------------------------------------------------------------


@triton.jit
def _rmsnorm_cast_fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    inv_rms_ptr,
    stride_x,
    stride_o,
    d_size: tl.constexpr,
    eps: tl.constexpr,
    block_d: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = x_ptr + row * stride_x
    o_base = out_ptr + row * stride_o

    ss = 0.0
    for d0 in range(0, d_size, block_d):
        offs = d0 + tl.arange(0, block_d)
        mask = offs < d_size
        x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)
    inv_rms = 1.0 / tl.sqrt(ss / d_size + eps)
    tl.store(inv_rms_ptr + row, inv_rms)

    for d0 in range(0, d_size, block_d):
        offs = d0 + tl.arange(0, block_d)
        mask = offs < d_size
        x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(o_base + offs, w * (x * inv_rms), mask=mask)


@triton.jit
def _rmsnorm_cast_bwd_kernel(
    x_ptr,
    w_ptr,
    dout_ptr,
    inv_rms_ptr,
    dx_ptr,
    stride_x,
    stride_do,
    stride_dx,
    d_size: tl.constexpr,
    block_d: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = x_ptr + row * stride_x
    do_base = dout_ptr + row * stride_do
    dx_base = dx_ptr + row * stride_dx
    ir = tl.load(inv_rms_ptr + row)

    dot = 0.0
    for d0 in range(0, d_size, block_d):
        offs = d0 + tl.arange(0, block_d)
        mask = offs < d_size
        x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32)
        dot += tl.sum((dy * w) * (x * ir), axis=0)
    c = dot / d_size

    for d0 in range(0, d_size, block_d):
        offs = d0 + tl.arange(0, block_d)
        mask = offs < d_size
        x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32)
        u = x * ir
        tl.store(dx_base + offs, ir * (dy * w - u * c), mask=mask)


class _RMSNormCastFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        orig_shape = x.shape
        d_size = orig_shape[-1]
        x2 = x.reshape(-1, d_size)
        if x2.stride(1) != 1:
            x2 = x2.contiguous()
        w_c = weight.contiguous()
        n_rows = x2.shape[0]
        out = torch.empty((n_rows, d_size), device=x.device, dtype=out_dtype)
        inv_rms = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = min(1024, triton.next_power_of_2(d_size))
        if n_rows > 0:
            _rmsnorm_cast_fwd_kernel[(n_rows,)](
                x2, w_c, out, inv_rms, x2.stride(0), out.stride(0), d_size=d_size, eps=eps, block_d=block_d, num_warps=4
            )
        ctx.save_for_backward(x2, w_c, inv_rms)
        ctx.orig_shape = orig_shape
        ctx.w_dtype = weight.dtype
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2, w_c, inv_rms = ctx.saved_tensors
        n_rows, d_size = x2.shape
        do2 = grad_out.reshape(n_rows, d_size)
        if do2.stride(1) != 1:
            do2 = do2.contiguous()
        dx = torch.empty((n_rows, d_size), device=x2.device, dtype=x2.dtype)
        block_d = min(1024, triton.next_power_of_2(d_size))
        if n_rows > 0:
            _rmsnorm_cast_bwd_kernel[(n_rows,)](
                x2,
                w_c,
                do2,
                inv_rms,
                dx,
                x2.stride(0),
                do2.stride(0),
                dx.stride(0),
                d_size=d_size,
                block_d=block_d,
                num_warps=4,
            )
        dw = None
        if ctx.needs_input_grad[1]:
            dw = (do2.float() * (x2.float() * inv_rms[:, None])).sum(dim=0).to(ctx.w_dtype)
        return dx.view(ctx.orig_shape), dw, None, None


def inkling2_rmsnorm_cast(x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    return _RMSNormCastFn.apply(x, weight, float(eps), out_dtype)


# ---------------------------------------------------------------------------
# 8. Fused residual cast+add kernels (zero intermediate fp32 copies)
# ---------------------------------------------------------------------------


@triton.jit
def _add_cast_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_elements,
    block_size: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * block_size + tl.arange(0, block_size)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, a + b, mask=mask)


class _AddCastFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        a_c = a.contiguous()
        b_c = b.contiguous()
        n = a_c.numel()
        out = torch.empty(a_c.shape, device=a_c.device, dtype=out_dtype)
        if n > 0:
            block_size = 1024
            _add_cast_kernel[(triton.cdiv(n, block_size),)](a_c, b_c, out, n, block_size=block_size, num_warps=4)
        ctx.a_dtype = a.dtype
        ctx.b_dtype = b.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        da = grad_out if grad_out.dtype == ctx.a_dtype else grad_out.to(ctx.a_dtype)
        if ctx.b_dtype == ctx.a_dtype:
            db = da
        elif grad_out.dtype == ctx.b_dtype:
            db = grad_out
        else:
            db = grad_out.to(ctx.b_dtype)
        return da, db, None


def inkling2_add_cast(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    return _AddCastFn.apply(a, b, out_dtype)
