"""Fused chunked linear + softcapped cross-entropy kernel for Inkling 2 / Inkling-2-Mini.

Replaces tiny-chunk linear cross-entropy implementations (which stream the 926 MB ``lm_head``
weight matrix 64+ times per step on 1k-4k batches) with large chunks (default 1024 tokens, ~0.38 GiB
bf16 buffer) and a single-launch two-pass Triton kernel that computes ``cap * tanh(raw / cap)``,
exact fp32 log-sum-exp, NLL loss, optional argmax accuracy, and the in-place softcap cross-entropy
gradient ``d_raw = scale * (softmax(softcap(raw)) - one_hot(target)) * (1 - tanh(raw / cap)^2)``
directly over the ``[M, V]`` bf16/fp16 logit buffer.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _softcap_ce_fwd_bwd_inplace_kernel(
    LOGITS_ptr,
    TARGETS_ptr,
    LOSS_ptr,
    PRED_ptr,
    stride_lm,
    V,
    INV_SCALE_ptr,
    SOFTCAP: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    IGNORE_INDEX: tl.constexpr,
    COMPUTE_PRED: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    target = tl.load(TARGETS_ptr + row).to(tl.int64)
    row_ptr = LOGITS_ptr + row * stride_lm

    if target == IGNORE_INDEX:
        tl.store(LOSS_ptr + row, 0.0)
        if COMPUTE_PRED:
            tl.store(PRED_ptr + row, 0)
        for v_off in range(0, V, BLOCK_V):
            offs = v_off + tl.arange(0, BLOCK_V)
            tl.store(row_ptr + offs, 0.0, mask=offs < V)
        return

    inv_softcap = 1.0 / SOFTCAP if HAS_SOFTCAP else 1.0

    # Pass 1: online max + sum_exp + target logit (and optional argmax) in fp32.
    m_i = -float("inf")
    l_i = 0.0
    t_logit = 0.0
    best_val = -float("inf")
    best_idx = tl.zeros((), dtype=tl.int64)

    for v_off in range(0, V, BLOCK_V):
        offs = v_off + tl.arange(0, BLOCK_V)
        mask = offs < V
        raw = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        z = SOFTCAP * tl.extra.cuda.libdevice.tanh(raw * inv_softcap) if HAS_SOFTCAP else raw
        z_masked = tl.where(mask, z, -float("inf"))
        b_max = tl.max(z_masked, axis=0)
        m_new = tl.maximum(m_i, b_max)
        l_i = l_i * tl.math.exp(m_i - m_new) + tl.sum(tl.where(mask, tl.math.exp(z_masked - m_new), 0.0), axis=0)
        m_i = m_new

        if (target >= v_off) and (target < v_off + BLOCK_V):
            t_logit = tl.sum(tl.where(offs == target, z, 0.0), axis=0)

        if COMPUTE_PRED:
            better = b_max > best_val
            best_val = tl.where(better, b_max, best_val)
            best_idx = tl.where(better, v_off + tl.argmax(z_masked, axis=0).to(tl.int64), best_idx)

    lse = m_i + tl.math.log(l_i)
    nll = lse - t_logit
    tl.store(LOSS_ptr + row, nll)
    if COMPUTE_PRED:
        tl.store(PRED_ptr + row, best_idx)

    # Pass 2: compute d_raw in-place over LOGITS_ptr in fp32, cast back to LOGITS_ptr dtype.
    scale = tl.load(INV_SCALE_ptr).to(tl.float32)
    for v_off in range(0, V, BLOCK_V):
        offs = v_off + tl.arange(0, BLOCK_V)
        mask = offs < V
        raw = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            th = tl.extra.cuda.libdevice.tanh(raw * inv_softcap)
            z = SOFTCAP * th
            p = tl.math.exp(z - lse)
            p = tl.where(offs == target, p - 1.0, p)
            d_raw = p * (1.0 - th * th) * scale
        else:
            p = tl.math.exp(raw - lse)
            p = tl.where(offs == target, p - 1.0, p)
            d_raw = p * scale
        tl.store(row_ptr + offs, d_raw, mask=mask)


class _ChunkedSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        softcap: float | None,
        ignore_index: int,
        reduction: str,
        chunk_size: int,
        return_predicted_tokens: bool,
    ):
        n_tok = hidden.shape[0]
        vocab_size = weight.shape[0]
        device = hidden.device
        dtype = hidden.dtype

        if n_tok == 0:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            ctx.save_for_backward(torch.empty_like(hidden), torch.empty(0, device=device))
            ctx.w_requires_grad = False
            preds = torch.empty((0,), dtype=torch.long, device=device) if return_predicted_tokens else None
            return zero, preds

        if hidden.stride(1) != 1:
            hidden = hidden.contiguous()
        if targets.stride(0) != 1:
            targets = targets.contiguous()

        valid_mask = targets != ignore_index
        if reduction == "mean":
            denom = valid_mask.sum().to(torch.float32).clamp(min=1.0)
            inv_scale = torch.reciprocal(denom)
        elif reduction == "sum":
            inv_scale = torch.ones((), dtype=torch.float32, device=device)
        else:
            raise ValueError(f"Unsupported reduction: {reduction!r}")

        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        d_hidden = torch.empty_like(hidden) if need_dh else None
        d_weight = torch.zeros(weight.shape, dtype=torch.float32, device=device) if need_dw else None

        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        preds = torch.empty((n_tok,), dtype=torch.long, device=device) if return_predicted_tokens else None
        has_softcap = softcap is not None and float(softcap) > 0.0
        cap_val = float(softcap) if has_softcap else 1.0

        # Align the logit buffer stride to 64 elements and split any non-8-aligned vocab tail (e.g. V=200058)
        # so the main GEMM stays 16-byte aligned and hits Hopper SM90 WGMMA instead of Ampere align2 fallback.
        eff_chunk = min(chunk_size, n_tok)
        v_pad = ((vocab_size + 63) // 64) * 64
        v_main = (vocab_size // 8) * 8
        has_tail = v_main < vocab_size
        w_main = weight[:v_main] if has_tail else weight
        w_main_t = w_main.t()
        w_tail = weight[v_main:] if has_tail else None
        w_tail_t = w_tail.t() if w_tail is not None else None

        logits_buf = torch.empty((eff_chunk, v_pad), dtype=dtype, device=device)
        row_losses = torch.empty((eff_chunk,), dtype=torch.float32, device=device)
        dummy_pred = torch.empty((1,), dtype=torch.long, device=device)

        for start in range(0, n_tok, eff_chunk):
            end = min(start + eff_chunk, n_tok)
            m = end - start
            h_c = hidden[start:end]
            t_c = targets[start:end]
            buf = logits_buf[:m]
            losses_c = row_losses[:m]
            preds_c = preds[start:end] if preds is not None else dummy_pred

            if has_tail:
                torch.mm(h_c, w_main_t, out=buf[:, :v_main])
                torch.mm(h_c, w_tail_t, out=buf[:, v_main:vocab_size])
            else:
                torch.mm(h_c, w_main_t, out=buf[:, :vocab_size])
            _softcap_ce_fwd_bwd_inplace_kernel[(m,)](
                buf,
                t_c,
                losses_c,
                preds_c,
                buf.stride(0),
                vocab_size,
                inv_scale,
                SOFTCAP=cap_val,
                HAS_SOFTCAP=has_softcap,
                IGNORE_INDEX=ignore_index,
                COMPUTE_PRED=return_predicted_tokens,
                BLOCK_V=4096,
                num_warps=8,
                num_stages=2,
            )
            total_loss = total_loss + losses_c.sum()
            if need_dh:
                assert d_hidden is not None
                dh_c = d_hidden[start:end]
                if has_tail:
                    torch.mm(buf[:, :v_main], w_main, out=dh_c)
                    dh_c.addmm_(buf[:, v_main:vocab_size], w_tail)
                else:
                    torch.mm(buf[:, :vocab_size], w_main, out=dh_c)
            if need_dw:
                assert d_weight is not None
                if has_tail:
                    d_weight[:v_main].add_(torch.mm(buf[:, :v_main].t(), h_c).float())
                    d_weight[v_main:].add_(torch.mm(buf[:, v_main:vocab_size].t(), h_c).float())
                else:
                    d_weight.add_(torch.mm(buf[:, :vocab_size].t(), h_c).float())

        loss = total_loss * inv_scale
        ctx.w_requires_grad = need_dw
        ctx.w_dtype = weight.dtype
        ctx.save_for_backward(
            d_hidden if d_hidden is not None else torch.empty(0, device=device),
            d_weight if d_weight is not None else torch.empty(0, device=device),
        )
        return loss, preds

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, grad_preds):
        d_hidden, d_weight = ctx.saved_tensors
        dh_out = None
        if ctx.needs_input_grad[0]:
            dh_out = d_hidden * grad_loss.to(d_hidden.dtype)
        dw_out = None
        if ctx.w_requires_grad and ctx.needs_input_grad[1]:
            dw_out = (d_weight * grad_loss.float()).to(ctx.w_dtype)
        return dh_out, dw_out, None, None, None, None, None, None


def inkling2_fused_linear_softcap_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    softcap: float | None = 30.0,
    ignore_index: int = -100,
    reduction: str = "mean",
    chunk_size: int = 1024,
    return_predicted_tokens: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused chunked linear + softcapped cross-entropy with large chunks (default 1024 tokens)."""
    return _ChunkedSoftcapCEFn.apply(
        hidden,
        weight,
        targets,
        softcap,
        ignore_index,
        reduction,
        chunk_size,
        return_predicted_tokens,
    )
