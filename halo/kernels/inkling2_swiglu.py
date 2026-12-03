"""Fused Triton SoftcappedSwiGLU for Inkling 2 and Inkling-2-Mini: computes
``(cap_g * tanh(g / cap_g)) * sigmoid(g) * (cap_u * tanh(u / cap_u))`` in fp32 registers with zero
intermediate fp32 HBM buffers and supports strided ``chunk(2, dim=-1)`` inputs directly."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_COLS = 1024


@triton.jit
def _softcapped_swiglu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    stride_g_row,
    stride_u_row,
    stride_o_row,
    n_cols,
    gate_cap: tl.constexpr,
    up_cap: tl.constexpr,
    inv_gate_cap: tl.constexpr,
    inv_up_cap: tl.constexpr,
    block_cols: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * block_cols + tl.arange(0, block_cols)
    mask = cols < n_cols

    g = tl.load(gate_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + row * stride_u_row + cols, mask=mask, other=0.0).to(tl.float32)

    tg = tl.extra.cuda.libdevice.tanh(g * inv_gate_cap)
    tu = tl.extra.cuda.libdevice.tanh(u * inv_up_cap)
    sig = tl.sigmoid(g)
    out = (gate_cap * tg) * sig * (up_cap * tu)

    tl.store(out_ptr + row * stride_o_row + cols, out, mask=mask)


@triton.jit
def _softcapped_swiglu_bwd_kernel(
    dout_ptr,
    gate_ptr,
    up_ptr,
    dgate_ptr,
    dup_ptr,
    stride_do_row,
    stride_g_row,
    stride_u_row,
    stride_dg_row,
    stride_du_row,
    n_cols,
    gate_cap: tl.constexpr,
    up_cap: tl.constexpr,
    inv_gate_cap: tl.constexpr,
    inv_up_cap: tl.constexpr,
    block_cols: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * block_cols + tl.arange(0, block_cols)
    mask = cols < n_cols

    dy = tl.load(dout_ptr + row * stride_do_row + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + row * stride_u_row + cols, mask=mask, other=0.0).to(tl.float32)

    tg = tl.extra.cuda.libdevice.tanh(g * inv_gate_cap)
    tu = tl.extra.cuda.libdevice.tanh(u * inv_up_cap)
    sig = tl.sigmoid(g)

    gs = gate_cap * tg
    us = up_cap * tu
    d_gs_sig = (1.0 - tg * tg) * sig + gs * sig * (1.0 - sig)
    dg = dy * us * d_gs_sig
    du = dy * (gs * sig) * (1.0 - tu * tu)

    tl.store(dgate_ptr + row * stride_dg_row + cols, dg, mask=mask)
    tl.store(dup_ptr + row * stride_du_row + cols, du, mask=mask)


@triton.jit
def _softcapped_swiglu_bwd_with_act_kernel(
    dout_ptr,
    gate_ptr,
    up_ptr,
    dgate_ptr,
    dup_ptr,
    act_ptr,
    stride_do_row,
    stride_g_row,
    stride_u_row,
    stride_dg_row,
    stride_du_row,
    stride_act_row,
    n_cols,
    gate_cap: tl.constexpr,
    up_cap: tl.constexpr,
    inv_gate_cap: tl.constexpr,
    inv_up_cap: tl.constexpr,
    block_cols: tl.constexpr,
):
    """Fused SoftcappedSwiGLU backward that also writes recomputed forward ``act``
    for zero extra HBM reads (eliminates saving ``activated`` across backward)."""
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * block_cols + tl.arange(0, block_cols)
    mask = cols < n_cols

    dy = tl.load(dout_ptr + row * stride_do_row + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + row * stride_u_row + cols, mask=mask, other=0.0).to(tl.float32)

    tg = tl.extra.cuda.libdevice.tanh(g * inv_gate_cap)
    tu = tl.extra.cuda.libdevice.tanh(u * inv_up_cap)
    sig = tl.sigmoid(g)

    gs = gate_cap * tg
    us = up_cap * tu
    gs_sig = gs * sig
    act = gs_sig * us
    d_gs_sig = (1.0 - tg * tg) * sig + gs_sig * (1.0 - sig)
    dg = dy * us * d_gs_sig
    du = dy * gs_sig * (1.0 - tu * tu)

    tl.store(dgate_ptr + row * stride_dg_row + cols, dg, mask=mask)
    tl.store(dup_ptr + row * stride_du_row + cols, du, mask=mask)
    tl.store(act_ptr + row * stride_act_row + cols, act, mask=mask)


def _as_2d_row_strided(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return a 2D ``[rows, cols]`` view with contiguous last dimension and its row stride."""
    if tensor.ndim == 2 and tensor.stride(1) == 1:
        return tensor, tensor.stride(0)
    flat = tensor.reshape(-1, tensor.shape[-1])
    if flat.stride(1) != 1:
        flat = flat.contiguous()
    return flat, flat.stride(0)


class _SoftcappedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        orig_shape = gate.shape
        g2, sg = _as_2d_row_strided(gate)
        u2, su = _as_2d_row_strided(up)
        n_rows, n_cols = g2.shape
        out = torch.empty((n_rows, n_cols), device=gate.device, dtype=gate.dtype)
        if n_rows > 0 and n_cols > 0:
            grid = (n_rows, triton.cdiv(n_cols, _BLOCK_COLS))
            _softcapped_swiglu_fwd_kernel[grid](
                g2,
                u2,
                out,
                sg,
                su,
                out.stride(0),
                n_cols,
                gate_cap=gate_cap,
                up_cap=up_cap,
                inv_gate_cap=1.0 / gate_cap,
                inv_up_cap=1.0 / up_cap,
                block_cols=_BLOCK_COLS,
                num_warps=4,
            )
        ctx.save_for_backward(gate, up)
        ctx.gate_cap = gate_cap
        ctx.up_cap = up_cap
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        orig_shape = gate.shape
        do2, sdo = _as_2d_row_strided(grad_out)
        g2, sg = _as_2d_row_strided(gate)
        u2, su = _as_2d_row_strided(up)
        n_rows, n_cols = g2.shape
        dgate = torch.empty((n_rows, n_cols), device=gate.device, dtype=gate.dtype)
        dup = torch.empty((n_rows, n_cols), device=up.device, dtype=up.dtype)
        if n_rows > 0 and n_cols > 0:
            grid = (n_rows, triton.cdiv(n_cols, _BLOCK_COLS))
            _softcapped_swiglu_bwd_kernel[grid](
                do2,
                g2,
                u2,
                dgate,
                dup,
                sdo,
                sg,
                su,
                dgate.stride(0),
                dup.stride(0),
                n_cols,
                gate_cap=ctx.gate_cap,
                up_cap=ctx.up_cap,
                inv_gate_cap=1.0 / ctx.gate_cap,
                inv_up_cap=1.0 / ctx.up_cap,
                block_cols=_BLOCK_COLS,
                num_warps=4,
            )
        return dgate.view(orig_shape), dup.view(orig_shape), None, None


def inkling2_softcapped_swiglu(
    gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float
) -> torch.Tensor:
    """Fused Triton forward+backward of ``Inkling2SoftcappedSwiGLU``."""
    return _SoftcappedSwiGLUFn.apply(gate, up, float(gate_cap), float(up_cap))
