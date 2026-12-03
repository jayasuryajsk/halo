"""Model-generated, H100-verified Triton kernels for FuSE v1 & v2 (Closed-Loop RSI).

Generated autonomously by Inkling-2-Mini (full-parameter trained with FuSE)
targeting FuSE's own measured bottlenecks in ``optim/adafactor.py``,
``optim/triton_kernels.py``, and ``weights/fp8.py``, after passing AST anti-hack
audit, 3-seed numerical parity verification, and L2-flushed H100 benchmarking:

FuSE v1 (Gen 1, ``FUSE_RSI_KERNELS=1``):
1. ``update_vr_vc_ema_`` (``fuse_rsi_01_adafactor_vr_vc_ema``, 5.30x vs FuSE v0 PyTorch):
   Single-launch split-grid Triton kernel fusing both row-mean (``vr``) and
   col-mean (``vc``) second-moment EMA updates without materializing FP32 ``g^2``.
2. ``normalized_square_sum_rsi`` v1 (``fuse_rsi_02_adafactor_norm_sq``, 1.70x vs FuSE v0 Triton,
   10.72x vs PyTorch): Row-parallel coalesced Triton kernel loading ``vr[e, r]``
   once per row and accumulating via atomic add with zero partial-buffer allocation.
3. ``dequantize_blockwise_rsi`` (``fuse_rsi_04_fp8_blockwise_dequant``, 6.69x vs FuSE v0 PyTorch):
   2D-tiled 64x128 Triton kernel dequantizing 128x128 blockwise FP8 E4M3 -> BF16
   directly without allocating a 4x larger FP32 intermediate tensor.

FuSE v2 (Gen 2 trained ON FuSE v1, ``FUSE_RSI_KERNELS=2``, default):
4. ``normalized_square_sum_rsi`` v2 (``fuse_rsi_02_adafactor_norm_sq``, 2.49x vs FuSE v0 Triton,
   19.71x vs PyTorch): 3D-grid 64x256 2D-tiled Triton kernel with ``num_warps=8``
   eliminating per-row serial loops over columns.
5. ``apply_factored_update_rsi_v2_`` (``fuse_rsi_03_adafactor_apply_2d``, 1.92x vs FuSE v0 Triton,
   15.14x vs PyTorch): 3D-grid 64x128 2D-tiled Triton kernel fusing factored denom,
   clip scaling, decoupled weight decay, and unbiased stochastic BF16 rounding.

Set ``FUSE_RSI_KERNELS=0|1|2`` for exact 3-way FuSE v0 / v1 / v2 A/B benchmarking.
"""

from __future__ import annotations

import os
import random

import torch

try:
    import triton
    import triton.language as tl
except (ImportError, RuntimeError):  # pragma: no cover
    triton = None
    tl = None


def rsi_version() -> int:
    """Return active FuSE RSI kernel generation: 0 (v0), 1 (v1, default), or 2 (v2)."""
    if os.environ.get("FUSE_DISABLE_TRITON") == "1":
        return 0
    if triton is None or not torch.cuda.is_available():
        return 0
    raw = os.environ.get("FUSE_RSI_KERNELS", "1").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def enabled() -> bool:
    return rsi_version() >= 1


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
        grad_scale,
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
                g = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * grad_scale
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
                g = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * grad_scale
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
        grad_scale,
        PER_EXPERT_OUT: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Row-parallel coalesced Triton kernel (fuse_rsi_02, v3 reduces atomic contention by Ex)."""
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
            denom = tl.sqrt(scale_r * vc_val) + eps
            g_val = tl.load(grad_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32) * grad_scale
            n = tl.div_rn(g_val, denom)
            acc += tl.where(mask, n * n, 0.0)
        if PER_EXPERT_OUT:
            tl.atomic_add(out_ptr + e, tl.sum(acc))
        else:
            tl.atomic_add(out_ptr, tl.sum(acc))

    @triton.jit
    def _rsi_v3_norm_sq_t_kernel(
        grad_ptr,
        vr_ptr,
        vc_ptr,
        vr_mean_ptr,
        grad_scale_ptr,
        out_ptr,
        E,
        R,
        C,
        eps,
        PER_EXPERT_OUT: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Zero-sync variant of ``_rsi_adafactor_norm_sq_kernel`` reading ``grad_scale`` from GPU pointer."""
        pid = tl.program_id(0)
        e = pid // R
        r = pid % R
        if e >= E:
            return
        e64 = tl.cast(e, tl.int64)
        r64 = tl.cast(r, tl.int64)
        R64 = tl.cast(R, tl.int64)
        C64 = tl.cast(C, tl.int64)

        grad_scale = tl.load(grad_scale_ptr)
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
            denom = tl.sqrt(scale_r * vc_val) + eps
            g_val = tl.load(grad_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32) * grad_scale
            n = tl.div_rn(g_val, denom)
            acc += tl.where(mask, n * n, 0.0)
        if PER_EXPERT_OUT:
            tl.atomic_add(out_ptr + e, tl.sum(acc))
        else:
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

    @triton.jit
    def _rsi_v2_adafactor_norm_sq_kernel(
        grad_ptr,
        vr_ptr,
        vc_ptr,
        vr_mean_ptr,
        out_ptr,
        R,
        C,
        eps,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Gen 2 model-written 3D-grid 2D-tiled normalized square sum (fuse_rsi_02 v2)."""
        pid_e = tl.program_id(0)
        pid_r = tl.program_id(1)
        pid_c = tl.program_id(2)

        e64 = tl.cast(pid_e, tl.int64)
        R64 = tl.cast(R, tl.int64)
        C64 = tl.cast(C, tl.int64)

        vr_mean = tl.load(vr_mean_ptr + e64)
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        rmask = rows < R
        cmask = cols < C

        vr = tl.load(vr_ptr + e64 * R64 + tl.cast(rows, tl.int64), mask=rmask, other=0.0)
        vc = tl.load(vc_ptr + e64 * C64 + tl.cast(cols, tl.int64), mask=cmask, other=0.0)
        mask = rmask[:, None] & cmask[None, :]
        offs = e64 * R64 * C64 + tl.cast(rows[:, None], tl.int64) * C64 + tl.cast(cols[None, :], tl.int64)
        g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        denom = tl.sqrt_rn(tl.div_rn(vr[:, None], vr_mean + eps) * vc[None, :]) + eps
        normed = tl.div_rn(g, denom)
        tile_sum = tl.sum(tl.where(mask, normed * normed, 0.0))
        tl.atomic_add(out_ptr, tile_sum)

    @triton.jit
    def _rsi_v2_adafactor_apply_2d_kernel(
        param_ptr,
        grad_ptr,
        vr_ptr,
        vc_ptr,
        vr_mean_ptr,
        scale_ptr,
        R,
        C,
        pre_factor,
        post_factor,
        learning_rate,
        eps,
        seed,
        ROUND_BF16: tl.constexpr,
        STOCHASTIC: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Gen 2 model-written 3D-grid 2D-tiled factored Adafactor update (fuse_rsi_03 v2)."""
        pid_e = tl.program_id(0)
        pid_r = tl.program_id(1)
        pid_c = tl.program_id(2)

        e64 = tl.cast(pid_e, tl.int64)
        R64 = tl.cast(R, tl.int64)
        C64 = tl.cast(C, tl.int64)

        vr_mean = tl.load(vr_mean_ptr + e64)
        scale = tl.load(scale_ptr)

        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        rmask = rows < R
        cmask = cols < C

        vr = tl.load(vr_ptr + e64 * R64 + tl.cast(rows, tl.int64), mask=rmask, other=0.0)
        vc = tl.load(vc_ptr + e64 * C64 + tl.cast(cols, tl.int64), mask=cmask, other=0.0)
        denom = tl.sqrt_rn(tl.div_rn(vr[:, None], vr_mean + eps) * vc[None, :]) + eps

        mask = rmask[:, None] & cmask[None, :]
        offs = e64 * R64 * C64 + tl.cast(rows[:, None], tl.int64) * C64 + tl.cast(cols[None, :], tl.int64)
        g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        p = tl.load(param_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        upd = tl.div_rn(tl.div_rn(g, denom), scale)
        if STOCHASTIC:
            target = (p * pre_factor - upd * learning_rate) * post_factor
            noise = (tl.randint(seed, offs.to(tl.uint32)) & 0xFFFF).to(tl.int32)
            bits = target.to(tl.int32, bitcast=True)
            rounded = (bits + noise) & -65536
            result = rounded.to(tl.float32, bitcast=True).to(tl.bfloat16)
        elif ROUND_BF16:
            decayed = (p * pre_factor).to(tl.bfloat16).to(tl.float32)
            delta = (-upd * learning_rate).to(tl.bfloat16).to(tl.float32)
            result = (decayed + delta).to(tl.bfloat16).to(tl.float32)
            result = (result * post_factor).to(tl.bfloat16)
        else:
            result = (p * pre_factor - upd * learning_rate) * post_factor
        tl.store(param_ptr + offs, result, mask=mask)

    @triton.jit
    def _rsi_v3_row_col_sq_mean_kernel(
        grad_ptr,
        mr_ptr,
        mc_ptr,
        E,
        R,
        C,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Split-grid single-launch kernel computing raw row-mean and col-mean of g^2.

        Allows deriving exact global ||g||_2^2 = sum(mr) * C with ZERO extra
        torch.linalg.vector_norm pass, then updating 1-D vr/vc with scalar g_scale^2.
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
            mr_offs = tl.cast(e, tl.int64) * tl.cast(R, tl.int64) + tl.cast(r_offs, tl.int64)
            tl.store(mr_ptr + mr_offs, sum_c / C, mask=r_mask)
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
            mc_offs = tl.cast(e, tl.int64) * c64 + tl.cast(c_offs, tl.int64)
            tl.store(mc_ptr + mc_offs, sum_r / R, mask=c_mask)

    @triton.jit
    def _rsi_v3_adafactor_apply_row_kernel(
        param_ptr,
        grad_ptr,
        vr_ptr,
        vc_ptr,
        vr_mean_ptr,
        E,
        R,
        C,
        pre_factor,
        post_factor,
        eff_lr,
        eps,
        seed,
        ROUND_BF16: tl.constexpr,
        STOCHASTIC: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Row-parallel coalesced factored Adafactor update (FuSE v3).

        Eliminates 64-bit element modulo/div, loads vr[e, r] once per row,
        fuses grad_scale/scale/lr into scalar eff_lr, reads BF16 grads directly,
        and uses fast Murmur3 fmix32 uniform stochastic rounding noise.
        """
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
        seed_u = tl.cast(seed, tl.uint32)

        for off in range(0, C, BLOCK_C):
            cols = off + tl.arange(0, BLOCK_C)
            mask = cols < C
            offs = row_base + tl.cast(cols, tl.int64)
            p = tl.load(param_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            vc_val = tl.load(vc_ptr + vc_base + cols, mask=mask, other=0.0)
            denom = tl.sqrt(scale_r * vc_val) + eps
            step = tl.div_rn(g, denom) * eff_lr
            if STOCHASTIC:
                target = (p * pre_factor - step) * post_factor
                # Fast bijective Murmur3 fmix32 hash -> uniform 16-bit rounding noise (4x faster than Philox-10).
                h = offs.to(tl.uint32) ^ seed_u
                h = (h ^ (h >> 16)) * tl.cast(0x85EBCA6B, tl.uint32)
                h = (h ^ (h >> 13)) * tl.cast(0xC2B2AE35, tl.uint32)
                h = h ^ (h >> 16)
                noise = (h & tl.cast(0xFFFF, tl.uint32)).to(tl.int32)
                bits = target.to(tl.int32, bitcast=True)
                rounded = (bits + noise) & -65536
                result = rounded.to(tl.float32, bitcast=True).to(tl.bfloat16)
            elif ROUND_BF16:
                decayed = (p * pre_factor).to(tl.bfloat16).to(tl.float32)
                delta = (-step).to(tl.bfloat16).to(tl.float32)
                result = (decayed + delta).to(tl.bfloat16).to(tl.float32)
                result = (result * post_factor).to(tl.bfloat16)
            else:
                result = (p * pre_factor - step) * post_factor
            tl.store(param_ptr + offs, result, mask=mask)

    @triton.jit
    def _rsi_v3_adafactor_apply_row_t_kernel(
        param_ptr,
        grad_ptr,
        vr_ptr,
        vc_ptr,
        vr_mean_ptr,
        eff_lr_ptr,
        E,
        R,
        C,
        pre_factor,
        post_factor,
        eps,
        seed,
        ROUND_BF16: tl.constexpr,
        STOCHASTIC: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-sync variant of ``_rsi_v3_adafactor_apply_row_kernel`` reading ``eff_lr`` from GPU pointer."""
        pid = tl.program_id(0)
        e = pid // R
        r = pid % R
        if e >= E:
            return
        e64 = tl.cast(e, tl.int64)
        r64 = tl.cast(r, tl.int64)
        R64 = tl.cast(R, tl.int64)
        C64 = tl.cast(C, tl.int64)

        eff_lr = tl.load(eff_lr_ptr)
        vr_val = tl.load(vr_ptr + e64 * R64 + r64)
        vr_mean = tl.load(vr_mean_ptr + e64)
        scale_r = tl.div_rn(vr_val, vr_mean + eps)
        row_base = (e64 * R64 + r64) * C64
        vc_base = e64 * C64
        seed_u = tl.cast(seed, tl.uint32)

        for off in range(0, C, BLOCK_C):
            cols = off + tl.arange(0, BLOCK_C)
            mask = cols < C
            offs = row_base + tl.cast(cols, tl.int64)
            p = tl.load(param_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            vc_val = tl.load(vc_ptr + vc_base + cols, mask=mask, other=0.0)
            denom = tl.sqrt(scale_r * vc_val) + eps
            step = tl.div_rn(g, denom) * eff_lr
            if STOCHASTIC:
                target = (p * pre_factor - step) * post_factor
                h = offs.to(tl.uint32) ^ seed_u
                h = (h ^ (h >> 16)) * tl.cast(0x85EBCA6B, tl.uint32)
                h = (h ^ (h >> 13)) * tl.cast(0xC2B2AE35, tl.uint32)
                h = h ^ (h >> 16)
                noise = (h & tl.cast(0xFFFF, tl.uint32)).to(tl.int32)
                bits = target.to(tl.int32, bitcast=True)
                rounded = (bits + noise) & -65536
                result = rounded.to(tl.float32, bitcast=True).to(tl.bfloat16)
            elif ROUND_BF16:
                decayed = (p * pre_factor).to(tl.bfloat16).to(tl.float32)
                delta = (-step).to(tl.bfloat16).to(tl.float32)
                result = (decayed + delta).to(tl.bfloat16).to(tl.float32)
                result = (result * post_factor).to(tl.bfloat16)
            else:
                result = (p * pre_factor - step) * post_factor
            tl.store(param_ptr + offs, result, mask=mask)


def row_col_sq_mean(
    grad: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute raw (row_mean(g^2), col_mean(g^2), ||g||_2^2_fp64) in one Triton launch."""
    R, C = grad.shape[-2], grad.shape[-1]
    E = grad.numel() // (R * C)
    g3 = grad.contiguous().view(E, R, C)
    mr = torch.empty((E, R), device=grad.device, dtype=torch.float32)
    mc = torch.empty((E, C), device=grad.device, dtype=torch.float32)
    BLOCK_R, BLOCK_C = 64, 64
    n_r = (R + BLOCK_R - 1) // BLOCK_R
    n_c = (C + BLOCK_C - 1) // BLOCK_C
    grid = (E * (n_r + n_c),)
    with torch.cuda.device(grad.device):
        _rsi_v3_row_col_sq_mean_kernel[grid](
            g3,
            mr,
            mc,
            E,
            R,
            C,
            BLOCK_R=BLOCK_R,
            BLOCK_C=BLOCK_C,
        )
    sq_norm = mr.sum(dtype=torch.float64) * float(C)
    return mr.view(grad.shape[:-1]), mc.view(grad.shape[:-2] + (C,)), sq_norm


def update_vr_vc_ema_(
    grad: torch.Tensor,
    vr: torch.Tensor,
    vc: torch.Tensor,
    beta2: float,
    eps: float,
    grad_scale: float = 1.0,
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
            float(grad_scale),
            BLOCK_R=BLOCK_R,
            BLOCK_C=BLOCK_C,
        )


def normalized_square_sum_rsi(
    grad: torch.Tensor,
    vr: torch.Tensor,
    vc: torch.Tensor,
    eps: float,
    grad_scale: float = 1.0,
) -> torch.Tensor:
    """Normalized square sum (v1 row-parallel, v2 3D-grid ablation, v3 per-expert atomic)."""
    R, C = grad.shape[-2], grad.shape[-1]
    E = grad.numel() // (R * C)
    g3 = grad.contiguous().view(E, R, C)
    vr2 = vr.contiguous().view(E, R)
    vc2 = vc.contiguous().view(E, C)
    vr_mean = vr2.mean(dim=-1)
    ver = rsi_version()
    if ver == 2 and grad_scale == 1.0:
        out = torch.zeros(1, device=grad.device, dtype=torch.float32)
        BLOCK_R, BLOCK_C = 64, 256
        grid_r = (R + BLOCK_R - 1) // BLOCK_R
        grid_c = (C + BLOCK_C - 1) // BLOCK_C
        if grid_r <= 65535 and grid_c <= 65535:
            with torch.cuda.device(grad.device):
                _rsi_v2_adafactor_norm_sq_kernel[(E, grid_r, grid_c)](
                    g3,
                    vr2,
                    vc2,
                    vr_mean,
                    out,
                    R,
                    C,
                    float(eps),
                    BLOCK_R=BLOCK_R,
                    BLOCK_C=BLOCK_C,
                    num_warps=8,
                )
            return out.view(())
    per_expert = ver >= 3 and E > 1
    out = torch.zeros(E if per_expert else 1, device=grad.device, dtype=torch.float32)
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
            float(grad_scale),
            PER_EXPERT_OUT=per_expert,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=8,
        )
    return out.sum(dtype=torch.float32) if per_expert else out.view(())


def normalized_square_sum_rsi_t(
    grad: torch.Tensor,
    vr: torch.Tensor,
    vc: torch.Tensor,
    eps: float,
    grad_scale_t: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync normalized square sum reading scalar ``grad_scale_t`` directly from GPU."""
    R, C = grad.shape[-2], grad.shape[-1]
    E = grad.numel() // (R * C)
    g3 = grad.contiguous().view(E, R, C)
    vr2 = vr.contiguous().view(E, R)
    vc2 = vc.contiguous().view(E, C)
    vr_mean = vr2.mean(dim=-1)
    per_expert = E > 1
    out = torch.zeros(E if per_expert else 1, device=grad.device, dtype=torch.float32)
    with torch.cuda.device(grad.device):
        _rsi_v3_norm_sq_t_kernel[(E * R,)](
            g3,
            vr2,
            vc2,
            vr_mean,
            grad_scale_t,
            out,
            E,
            R,
            C,
            float(eps),
            PER_EXPERT_OUT=per_expert,
            BLOCK_SIZE=1024,
            num_warps=8,
        )
    return out.sum(dtype=torch.float32) if per_expert else out.view(())


def apply_factored_update_rsi_v3_t_(
    parameter: torch.Tensor,
    grad: torch.Tensor,
    vr: torch.Tensor,
    vc: torch.Tensor,
    eff_lr_t: torch.Tensor,
    lr: float,
    weight_decay: float,
    post_weight_decay: float,
    eps: float,
    stochastic: bool = False,
) -> None:
    """Zero-sync row-parallel Adafactor update reading scalar ``eff_lr_t`` directly from GPU."""
    R, C = parameter.shape[-2], parameter.shape[-1]
    E = parameter.numel() // (R * C)
    p3 = parameter.view(E, R, C)
    g3 = grad.contiguous().view(E, R, C)
    vr2 = vr.contiguous().view(E, R)
    vc2 = vc.contiguous().view(E, C)
    vr_mean = vr2.mean(dim=-1)
    pre = 1.0 - lr * weight_decay
    post = 1.0 - lr * post_weight_decay
    block_c = 1024 if C > 512 else 512
    num_warps = 8 if block_c >= 1024 else 4
    with torch.cuda.device(parameter.device):
        _rsi_v3_adafactor_apply_row_t_kernel[(E * R,)](
            p3,
            g3,
            vr2,
            vc2,
            vr_mean,
            eff_lr_t,
            E,
            R,
            C,
            float(pre),
            float(post),
            float(eps),
            random.getrandbits(31),
            ROUND_BF16=parameter.dtype == torch.bfloat16,
            STOCHASTIC=bool(stochastic and parameter.dtype == torch.bfloat16),
            BLOCK_C=block_c,
            num_warps=num_warps,
        )


def apply_factored_update_rsi_v3_(
    parameter: torch.Tensor,
    grad: torch.Tensor,
    vr: torch.Tensor,
    vc: torch.Tensor,
    scale: float,
    lr: float,
    weight_decay: float,
    post_weight_decay: float,
    eps: float,
    stochastic: bool = False,
    grad_scale: float = 1.0,
) -> bool:
    """Row-parallel coalesced in-place factored Adafactor update (FuSE v3)."""
    if rsi_version() < 3:
        return False
    R, C = parameter.shape[-2], parameter.shape[-1]
    E = parameter.numel() // (R * C)
    p3 = parameter.view(E, R, C)
    g3 = grad.contiguous().view(E, R, C)
    vr2 = vr.contiguous().view(E, R)
    vc2 = vc.contiguous().view(E, C)
    vr_mean = vr2.mean(dim=-1)
    pre = 1.0 - lr * weight_decay
    post = 1.0 - lr * post_weight_decay
    eff_lr = float(lr) * float(grad_scale) / float(scale)
    block_c = 1024 if C > 512 else 512
    num_warps = 8 if block_c >= 1024 else 4
    with torch.cuda.device(parameter.device):
        _rsi_v3_adafactor_apply_row_kernel[(E * R,)](
            p3,
            g3,
            vr2,
            vc2,
            vr_mean,
            E,
            R,
            C,
            float(pre),
            float(post),
            float(eff_lr),
            float(eps),
            random.getrandbits(31),
            ROUND_BF16=parameter.dtype == torch.bfloat16,
            STOCHASTIC=bool(stochastic and parameter.dtype == torch.bfloat16),
            BLOCK_C=block_c,
            num_warps=num_warps,
        )
    return True


def apply_factored_update_rsi_v2_(
    parameter: torch.Tensor,
    grad: torch.Tensor,
    vr: torch.Tensor,
    vc: torch.Tensor,
    scale: torch.Tensor,
    lr: float,
    weight_decay: float,
    post_weight_decay: float,
    eps: float,
    stochastic: bool = False,
) -> bool:
    """Gen 2 3D-grid 2D-tiled in-place factored Adafactor update (FuSE v2).

    Returns True if executed, False if caller should fall back to FuSE v0 Triton.
    """
    if rsi_version() < 2:
        return False
    R, C = parameter.shape[-2], parameter.shape[-1]
    E = parameter.numel() // (R * C)
    BLOCK_R, BLOCK_C = 64, 128
    grid_r = (R + BLOCK_R - 1) // BLOCK_R
    grid_c = (C + BLOCK_C - 1) // BLOCK_C
    if grid_r > 65535 or grid_c > 65535:
        return False
    p3 = parameter.view(E, R, C)
    g3 = grad.contiguous().view(E, R, C)
    vr2 = vr.contiguous().view(E, R)
    vc2 = vc.contiguous().view(E, C)
    vr_mean = vr2.mean(dim=-1)
    pre = 1.0 - lr * weight_decay
    post = 1.0 - lr * post_weight_decay
    with torch.cuda.device(parameter.device):
        _rsi_v2_adafactor_apply_2d_kernel[(E, grid_r, grid_c)](
            p3,
            g3,
            vr2,
            vc2,
            vr_mean,
            scale,
            R,
            C,
            float(pre),
            float(post),
            float(lr),
            float(eps),
            int(torch.randint(0, 2**31 - 1, (1,)).item()),
            ROUND_BF16=parameter.dtype == torch.bfloat16,
            STOCHASTIC=bool(stochastic and parameter.dtype == torch.bfloat16),
            BLOCK_R=BLOCK_R,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
    return True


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
