"""Fused CUDA kernels for large factored Adafactor tensors.

The persistent Adafactor statistics are still updated by PyTorch reductions.
These kernels fuse the expensive normalization/RMS pass and the final
normalization + clipping + decoupled decay + parameter update pass.  They are
optional: CPU, non-CUDA, and environments without Triton keep the reference
PyTorch implementation.
"""

from __future__ import annotations

import os

import torch

try:  # Triton is CUDA-only in our deployment, but the package imports on CI.
    import triton
    import triton.language as tl
except (ImportError, RuntimeError):  # pragma: no cover - backend dependent
    triton = None
    tl = None


# TRITON_INTERPRET=1 runs the kernels on CPU tensors (tests only).
# FUSE_DISABLE_TRITON=1 forces the PyTorch reference path.
_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def available() -> bool:
    if os.environ.get("FUSE_DISABLE_TRITON") == "1":
        return False
    return triton is not None and (torch.cuda.is_available() or _INTERPRET)


def _device_ok(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda or _INTERPRET


def _on_device(tensor: torch.Tensor):
    """Triton launches on the current device; pin it to the tensor's GPU."""
    if tensor.is_cuda:
        return torch.cuda.device(tensor.device)
    import contextlib

    return contextlib.nullcontext()


if triton is not None:

    @triton.jit
    def _sum_normalized_square_kernel(
        grad_ptr,
        vr_ptr,
        vc_ptr,
        vr_mean_ptr,
        sum_ptr,
        n_elements: tl.constexpr,
        n_rows: tl.constexpr,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        # Expert stacks exceed 2**31 elements (288 x 4096 x 4096), so the
        # flat offset must be computed in int64.
        offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        column = offsets % n_cols
        row_and_lead = offsets // n_cols
        row = row_and_lead % n_rows
        lead = row_and_lead // n_rows

        grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        vr = tl.load(vr_ptr + lead * n_rows + row, mask=mask, other=0.0)
        vc = tl.load(vc_ptr + lead * n_cols + column, mask=mask, other=0.0)
        vr_mean = tl.load(vr_mean_ptr + lead, mask=mask, other=1.0)
        denom = tl.sqrt_rn(tl.div_rn(vr, vr_mean + eps) * vc) + eps
        normalized = tl.div_rn(grad, denom)
        block_sum = tl.sum(tl.where(mask, normalized * normalized, 0.0), axis=0)
        tl.store(sum_ptr + tl.program_id(0), block_sum)


    @triton.jit
    def _apply_factored_update_kernel(
        parameter_ptr,
        grad_ptr,
        vr_ptr,
        vc_ptr,
        vr_mean_ptr,
        scale_ptr,
        n_elements: tl.constexpr,
        n_rows: tl.constexpr,
        n_cols: tl.constexpr,
        pre_factor,
        post_factor,
        learning_rate,
        eps: tl.constexpr,
        seed,
        ROUND_BF16: tl.constexpr,
        STOCHASTIC: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        # Expert stacks exceed 2**31 elements (288 x 4096 x 4096), so the
        # flat offset must be computed in int64.
        offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        column = offsets % n_cols
        row_and_lead = offsets // n_cols
        row = row_and_lead % n_rows
        lead = row_and_lead // n_rows

        parameter = tl.load(
            parameter_ptr + offsets, mask=mask, other=0.0
        ).to(tl.float32)
        grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        vr = tl.load(vr_ptr + lead * n_rows + row, mask=mask, other=0.0)
        vc = tl.load(vc_ptr + lead * n_cols + column, mask=mask, other=0.0)
        vr_mean = tl.load(vr_mean_ptr + lead, mask=mask, other=1.0)
        scale = tl.load(scale_ptr)
        denom = tl.sqrt_rn(tl.div_rn(vr, vr_mean + eps) * vc) + eps
        update = tl.div_rn(tl.div_rn(grad, denom), scale)
        if STOCHASTIC:
            # Unbiased stochastic rounding to BF16, matching
            # optim.stochastic_round_to_bf16: add 16 random low bits to the
            # FP32 pattern and truncate. The random stream is keyed on the
            # low 32 bits of the offset; elements 2**32 apart share noise,
            # which leaves every element's rounding unbiased.
            target = (parameter * pre_factor - update * learning_rate) * post_factor
            noise = (tl.randint(seed, offsets.to(tl.uint32)) & 0xFFFF).to(tl.int32)
            bits = target.to(tl.int32, bitcast=True)
            rounded = (bits + noise) & -65536
            result = rounded.to(tl.float32, bitcast=True).to(tl.bfloat16)
        elif ROUND_BF16:
            # Preserve the historical BF16 semantics without materializing
            # intermediate tensors or traversing the expert weights three
            # times: R(R(R(p * pre) + R(-lr * u)) * post).
            decayed = (parameter * pre_factor).to(tl.bfloat16).to(tl.float32)
            delta = (-update * learning_rate).to(tl.bfloat16).to(tl.float32)
            result = (decayed + delta).to(tl.bfloat16).to(tl.float32)
            result = (result * post_factor).to(tl.bfloat16)
        else:
            result = (parameter * pre_factor - update * learning_rate)
            result = result * post_factor
        tl.store(parameter_ptr + offsets, result, mask=mask)


def normalized_square_sum(
    grad: torch.Tensor,
    vr: torch.Tensor,
    vc: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Return sum((grad / factored_denom)**2) without a full-size buffer."""
    if not available() or not _device_ok(grad):
        raise RuntimeError("Triton Adafactor kernel requires CUDA")
    if grad.ndim < 2 or not (grad.is_contiguous() and vr.is_contiguous()
                             and vc.is_contiguous()):
        raise ValueError("fused factored update requires contiguous 2-D+ tensors")
    n_rows, n_cols = grad.shape[-2:]
    vr_mean = vr.mean(dim=-1)
    block = 1024
    grid = (triton.cdiv(grad.numel(), block),)
    partials = torch.empty(grid[0], dtype=torch.float32, device=grad.device)
    with _on_device(grad):
        _sum_normalized_square_kernel[grid](
            grad,
            vr,
            vc,
            vr_mean,
            partials,
            n_elements=grad.numel(),
            n_rows=n_rows,
            n_cols=n_cols,
            eps=eps,
            BLOCK_SIZE=block,
            num_warps=8,
        )
    return partials.sum(dtype=torch.float32)


def apply_factored_update_(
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
) -> None:
    """Fused in-place Adafactor update for one contiguous factored tensor.

    ``stochastic`` rounds the BF16 result stochastically (unbiased), in the
    same pass, instead of the historical round-to-nearest sequence."""
    if not available() or not _device_ok(parameter):
        raise RuntimeError("Triton Adafactor kernel requires CUDA")
    if parameter.shape != grad.shape or parameter.ndim < 2:
        raise ValueError("parameter and gradient must share a 2-D+ shape")
    if not all(t.is_contiguous() for t in (parameter, grad, vr, vc)):
        raise ValueError("fused factored update requires contiguous tensors")

    n_rows, n_cols = parameter.shape[-2:]
    vr_mean = vr.mean(dim=-1)
    pre = 1.0 - lr * weight_decay
    post = 1.0 - lr * post_weight_decay
    block = 256
    grid = (triton.cdiv(parameter.numel(), block),)
    with _on_device(parameter):
        _apply_factored_update_kernel[grid](
            parameter,
            grad,
            vr,
            vc,
            vr_mean,
            scale,
            n_elements=parameter.numel(),
            n_rows=n_rows,
            n_cols=n_cols,
            pre_factor=pre,
            post_factor=post,
            learning_rate=lr,
            eps=eps,
            seed=int(torch.randint(0, 2**31 - 1, (1,)).item()),
            ROUND_BF16=parameter.dtype == torch.bfloat16,
            STOCHASTIC=bool(stochastic and parameter.dtype == torch.bfloat16),
            BLOCK_SIZE=block,
            num_warps=8,
        )
