"""Blockwise FP8 (e4m3) checkpoints, as shipped by DeepSeek, GLM and Qwen.

A quantised weight ``W`` is stored as FP8 codes plus a ``weight_scale_inv``
tensor holding one inverse scale per 2-D block, so ``W ~= codes * scale_inv``
within each block.
"""

from __future__ import annotations

import math

import torch

FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)


def scale_name_for(key: str, state: dict[str, torch.Tensor]) -> str | None:
    """Name of the inverse-scale tensor that belongs to quantised tensor ``key``."""
    candidates = []
    if key.endswith(".weight"):
        candidates.append(key[: -len(".weight")] + ".weight_scale_inv")
    candidates += [key + "_scale_inv", key + ".weight_scale_inv"]
    return next((name for name in candidates if name in state), None)


def is_fp8(tensor: torch.Tensor) -> bool:
    return tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)


def _blocks(shape: torch.Size, scale_shape: torch.Size | tuple[int, ...]):
    rows, cols = shape[-2:]
    scale_rows, scale_cols = scale_shape[-2:]
    if rows % scale_rows or cols % scale_cols:
        raise ValueError(f"tensor {tuple(shape)} is incompatible with scale {tuple(scale_shape)}")
    leading = math.prod(shape) // (rows * cols)
    if math.prod(scale_shape) != leading * scale_rows * scale_cols:
        raise ValueError(f"scale {tuple(scale_shape)} does not match tensor {tuple(shape)}")
    return leading, scale_rows, rows // scale_rows, scale_cols, cols // scale_cols


def dequantize_blockwise(codes: torch.Tensor, scale_inv: torch.Tensor,
                         dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    leading, srows, brows, scols, bcols = _blocks(codes.shape, scale_inv.shape)
    if dtype == torch.bfloat16 and codes.is_cuda and scale_inv.is_cuda:
        from ..optim import rsi_kernels

        if rsi_kernels.enabled():
            return rsi_kernels.dequantize_blockwise_rsi(codes, scale_inv, leading, srows, brows, scols, bcols)
    blocked = codes.float().reshape(leading, srows, brows, scols, bcols)
    scale = scale_inv.float().reshape(leading, srows, scols).unsqueeze(2).unsqueeze(-1)
    return (blocked * scale).to(dtype).reshape(codes.shape)


def quantize_blockwise(value: torch.Tensor, scale_shape: torch.Size | tuple[int, ...],
                       existing_scale_inv: torch.Tensor | None = None,
                       dtype: torch.dtype = torch.float8_e4m3fn
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantise ``value`` to blockwise FP8.

    With ``existing_scale_inv`` a block keeps its scale unless the new values
    would overflow it, so dequantise -> quantise is the identity at zero
    learning rate.
    """
    leading, srows, brows, scols, bcols = _blocks(value.shape, scale_shape)
    blocked = value.float().reshape(leading, srows, brows, scols, bcols)
    required = blocked.abs().amax(dim=(2, 4)).div(FP8_MAX).clamp_min_(1e-12)
    if existing_scale_inv is None:
        scale = required
    else:
        scale = torch.maximum(existing_scale_inv.float().reshape(leading, srows, scols), required)
    codes = (blocked.div(scale.unsqueeze(2).unsqueeze(-1))
             .clamp_(-FP8_MAX, FP8_MAX).to(dtype).reshape(value.shape))
    return codes, scale.to(torch.bfloat16).reshape(scale_shape)


def leading_slices(tensor: torch.Tensor, max_elements: int = 1 << 28):
    """Slices over the leading (expert) axis that keep FP32 temporaries bounded."""
    if tensor.dim() < 3 or tensor.numel() <= max_elements:
        yield slice(None)
        return
    step = max(1, max_elements // tensor[0].numel())
    for start in range(0, tensor.shape[0], step):
        yield slice(start, min(start + step, tensor.shape[0]))


def quantize_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row e4m3 quantisation used for compressed gradient exchange."""
    amax = rows.abs().amax(dim=-1, keepdim=True).float()
    scale = (amax / FP8_MAX).clamp_min_(1e-30)
    codes = (rows.float() / scale).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return codes, scale
