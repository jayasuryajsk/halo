"""Model-generated, H100-verified Triton kernels for FuSE v1 (Closed-Loop RSI).

Generated autonomously by Inkling-2-Mini (Gen 1, full-parameter trained with FuSE)
targeting FuSE's own measured bottlenecks in ``optim/adafactor.py``,
``optim/triton_kernels.py``, and ``weights/fp8.py``, after passing AST anti-hack
audit, 3-seed numerical parity verification, and L2-flushed H100 benchmarking:

1. ``update_vr_vc_ema_`` (``fuse_rsi_01_adafactor_vr_vc_ema``, 5.30x vs FuSE v0 PyTorch):
   Single-launch split-grid Triton kernel fusing both row-mean (``vr``) and
   col-mean (``vc``) second-moment EMA updates without materializing FP32 ``g^2``.
2. ``normalized_square_sum_rsi`` (``fuse_rsi_02_adafactor_norm_sq``, 1.70x vs FuSE v0 Triton,
   10.72x vs PyTorch): Row-parallel coalesced Triton kernel loading ``vr[e, r]``
   once per row and accumulating via atomic add with zero partial-buffer allocation.
3. ``dequantize_blockwise_rsi`` (``fuse_rsi_04_fp8_blockwise_dequant``, 6.69x vs FuSE v0 PyTorch):
   2D-tiled 64x128 Triton kernel dequantizing 128x128 blockwise FP8 E4M3 -> BF16
   directly without allocating a 4x larger FP32 intermediate tensor.

Set ``FUSE_RSI_KERNELS=0`` to disable and revert to FuSE v0 for A/B benchmarking.
"""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except (ImportError, RuntimeError):  # pragma: no cover
    triton = None
    tl = None


def enabled() -> bool:
    if os.environ.get("FUSE_RSI_KERNELS", "1") == "0":
        return False
    if os.environ.get("FUSE_DISABLE_TRITON") == "1":
        return False
    return triton is not None and torch.cuda.is_available()


if triton is not None:

    @triton.jit
    def _rsi_adafactor_vr_vc_ema_kernel(
        grad_ptr,
        vr_ptr,
        vc_ptr,
        E,
        R,
        C,
        beta2,
        eps,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Model-written split-grid single-launch Triton kernel (fuse_rsi_01).

        First E * ceil(R/BLOCK_R) programs update vr in-place; remaining
        E * ceil(C/BLOCK_C) programs update vc in-place concurrently.
        """
        pid = tl.program_id(0)
        n_r_blocks = tl.cdiv(R, BLOCK_R)
        n_c_blocks = tl.cdiv(C, BLOCK_C)
        total_r_programs = E * n_r_blocks
        rc = tl.cast(R, tl.int64) * tl.cast(C, tl.int64)
        c64 = tl.cast(C, tl.int64)

        if pid < total_r_programs:
            e = pid // n_r_blocks
            rb = pid % n_r_blocks
            r_offs = rb * BLOCK_R + tl.arange(0, BLOCK_R)
            r_mask = r_offs < R
            e_base = tl.cast(e, tl.int64) * rc
            sum_c = tl.zeros((BLOCK_R,), dtype=tl.float32)
            for c_start in range(0, C, BLOCK_C):
                c_offs = c_start + tl.arange(0, BLOCK_C)
                c_mask = c_offs < C
                offsets = e_base + tl.cast(r_offs[:, None], tl.int64) * c64 + tl.cast(c_offs[None, :], tl.int64)
                mask = r_mask[:, None] & c_mask[None, :]
                g = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                sum_c += tl.sum(g * g, axis=1)
            mean_c = sum_c / C
            vr_offs = tl.cast(e, tl.int64) * tl.cast(R, tl.int64) + tl.cast(r_offs, tl.int64)
            vr_old = tl.load(vr_ptr + vr_offs, mask=r_mask, other=0.0)
            vr_new = beta2 * vr_old + (1.0 - beta2) * (mean_c + eps)
            tl.store(vr_ptr + vr_offs, vr_new, mask=r_mask)
        else:
            pid_c = pid - total_r_programs
            e = pid_c // n_c_blocks
            cb = pid_c % n_c_blocks
            c_offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
            c_mask = c_offs < C
            e_base = tl.cast(e, tl.int64) * rc
            sum_r = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for r_start in range(0, R, BLOCK_R):
                r_offs = r_start + tl.arange(0, BLOCK_R)
                r_mask = r_offs < R
                offsets = e_base + tl.cast(r_offs[:, None], tl.int64) * c64 + tl.cast(c_offs[None, :], tl.int64)
                mask = r_mask[:, None] & c_mask[None, :]
                g = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                sum_r += tl.sum(g * g, axis=0)
            mean_r = sum_r / R
            vc_offs = tl.cast(e, tl.int64) * c64 + tl.cast(c_offs, tl.int64)
            vc_old = tl.load(vc_ptr + vc_offs, mask=c_mask, other=0.0)
            vc_new = beta2 * vc_old + (1.0 - beta2) * (mean_r + eps)
            tl.store(vc_ptr + vc_offs, vc_new, mask=c_mask)

    @triton.jit
    def _rsi_adafactor_norm_sq_kernel(
        grad_ptr,
        vr_ptr,
        vc_ptr,
        vr_mean_ptr,
        out_ptr,
        E,
        R,
        C,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Model-written row-parallel coalesced Triton kernel (fuse_rsi_02)."""
        pid = tl.program_id(0)
        e = pid // R
        r = pid % R
        if e >= E:
            return
        e64 = tl.cast(e, tl.int64)
        r64 = tl.cast(r, tl.int64)
        R64 = tl.cast(R, tl.int64)
        C64 = tl.cast(C, tl.int64)

        vr_val = tl.load(vr_ptr + e64 * R64 + r64)
        vr_mean = tl.load(vr_mean_ptr + e64)
        scale_r = tl.div_rn(vr_val, vr_mean + eps)
        row_base = (e64 * R64 + r64) * C64
        vc_base = e64 * C64

        acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        for off in range(0, C, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < C
            vc_val = tl.load(vc_ptr + vc_base + cols, mask=mask, other=0.0)
            denom = tl.sqrt_rn(scale_r * vc_val) + eps
            g_val = tl.load(grad_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
            n = tl.div_rn(g_val, denom)
            acc += tl.where(mask, n * n, 0.0)
        tl.atomic_add(out_ptr, tl.sum(acc))

    @triton.jit
    def _rsi_fp8_blockwise_dequant_kernel(
        codes_ptr,
        scale_ptr,
        out_ptr,
        E,
        M,
        N,
        SROWS,
        SCOLS,
        BROWS: tl.constexpr,
        BCOLS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Model-written 2D-tiled FP8 E4M3 -> BF16 blockwise dequantizer (fuse_rsi_04)."""
        pid = tl.program_id(0)
        m_blocks = tl.cdiv(M, BLOCK_M)
        n_blocks = tl.cdiv(N, BLOCK_N)
        total_blocks = E * m_blocks * n_blocks
        if pid >= total_blocks:
            return
        e = pid // (m_blocks * n_blocks)
        rem = pid % (m_blocks * n_blocks)
        mb = rem // n_blocks
        nb = rem % n_blocks

        offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

        e64 = tl.cast(e, tl.int64)
        M64 = tl.cast(M, tl.int64)
        N64 = tl.cast(N, tl.int64)
        data_offs = e64 * M64 * N64 + tl.cast(offs_m[:, None], tl.int64) * N64 + tl.cast(offs_n[None, :], tl.int64)
        code_f = tl.load(codes_ptr + data_offs, mask=mask, other=0.0).to(tl.float32)

        sr = offs_m[:, None] // BROWS
        sc = offs_n[None, :] // BCOLS
        s_offs = e64 * tl.cast(SROWS * SCOLS, tl.int64) + tl.cast(sr, tl.int64) * tl.cast(SCOLS, tl.int64) + tl.cast(sc, tl.int64)
        scale_f = tl.load(scale_ptr + s_offs, mask=mask, other=0.0).to(tl.float32)

        tl.store(out_ptr + data_offs, (code_f * scale_f).to(tl.bfloat16), mask=mask)


def update_vr_vc_ema_(
    grad: torch.Tensor,
    vr: torch.Tensor,
    vc: torch.Tensor,
    beta2: float,
    eps: float,
) -> None:
    """In-place fused row+col second-moment EMA update for 2-D+ contiguous gradients."""
    R, C = grad.shape[-2], grad.shape[-1]
    E = grad.numel() // (R * C)
    g3 = grad.contiguous().view(E, R, C)
    vr2 = vr.view(E, R)
    vc2 = vc.view(E, C)
    BLOCK_R, BLOCK_C = 64, 64
    n_r = (R + BLOCK_R - 1) // BLOCK_R
    n_c = (C + BLOCK_C - 1) // BLOCK_C
    grid = (E * (n_r + n_c),)
    with torch.cuda.device(grad.device):
        _rsi_adafactor_vr_vc_ema_kernel[grid](
            g3,
            vr2,
            vc2,
            E,
            R,
            C,
            float(beta2),
            float(eps),
            BLOCK_R=BLOCK_R,
            BLOCK_C=BLOCK_C,
        )


def normalized_square_sum_rsi(
    grad: torch.Tensor,
    vr: torch.Tensor,
    vc: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Row-parallel coalesced normalized square sum (1.70x faster than FuSE v0 Triton)."""
    R, C = grad.shape[-2], grad.shape[-1]
    E = grad.numel() // (R * C)
    g3 = grad.contiguous().view(E, R, C)
    vr2 = vr.contiguous().view(E, R)
    vc2 = vc.contiguous().view(E, C)
    vr_mean = vr2.mean(dim=-1)
    out = torch.zeros(1, device=grad.device, dtype=torch.float32)
    BLOCK_SIZE = 1024
    grid = (E * R,)
    with torch.cuda.device(grad.device):
        _rsi_adafactor_norm_sq_kernel[grid](
            g3,
            vr2,
            vc2,
            vr_mean,
            out,
            E,
            R,
            C,
            float(eps),
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=8,
        )
    return out.view(())


def dequantize_blockwise_rsi(
    codes: torch.Tensor,
    scale_inv: torch.Tensor,
    leading: int,
    srows: int,
    brows: int,
    scols: int,
    bcols: int,
) -> torch.Tensor:
    """Fused blockwise FP8 E4M3 -> BF16 dequantization (6.69x faster than FuSE v0)."""
    M, N = codes.shape[-2], codes.shape[-1]
    c3 = codes.contiguous().view(leading, M, N)
    s3 = scale_inv.contiguous().view(leading, srows, scols)
    out = torch.empty((leading, M, N), device=codes.device, dtype=torch.bfloat16)
    BLOCK_M, BLOCK_N = 64, 128
    m_blocks = (M + BLOCK_M - 1) // BLOCK_M
    n_blocks = (N + BLOCK_N - 1) // BLOCK_N
    grid = (leading * m_blocks * n_blocks,)
    with torch.cuda.device(codes.device):
        _rsi_fp8_blockwise_dequant_kernel[grid](
            c3,
            s3,
            out,
            leading,
            M,
            N,
            srows,
            scols,
            BROWS=brows,
            BCOLS=bcols,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
    return out.view(codes.shape)
