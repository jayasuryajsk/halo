# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @jayasuryajsk
- Branch of the public fork that holds the final code: work

## What changed and why

We replaced the primary compute and activation-memory bottlenecks of Halo's Inkling-2 / Inkling-2-Mini training path with custom fused Triton kernels and checkpointing improvements (all gated via `HALO_INKLING2_*` flags in `halo/env.py`, zero new dependencies, zero edits to sensitive paths):

- **SM90-tuned Triton FlashAttention (`halo/kernels/inkling2_attention.py`, `halo/models/attention/inkling2_relative_flex.py`):** Native online-softmax FlashAttention supporting compact `[B, H, Q, R]` relative position logits, per-token sinks, sliding window, packed `doc_ids`, and 2D padding masks with direct `[B, S, H_q, D]` output layout (eliminating FlexAttention's per-row padding/compile overhead and transpose copies).
- **Fused Triton SoftcappedSwiGLU, Attention Residuals & MoE (`halo/kernels/inkling2_swiglu.py`, `halo/kernels/inkling2_residuals.py`, `halo/kernels/inkling2_moe.py`):** Analytic backward for softcapped SwiGLU, single-pass multi-query HBM loading for `BlockAttentionResidual` / `MessageAttentionResidual`, and deterministic zero-atomic MoE gather + `grouped_mm` + fp32-accumulated weighted combine eliminating fp32 `[8*S, H]` intermediate buffers.
- **Fused Elementwise/Conv Ops & Checkpointed Loop Messages (`halo/kernels/inkling2_ops.py`, `halo/models/families/inkling2.py`):** Direct `[B, S, H]` causal short & dynamic convolutions with packed-document isolation, unweighted/dual RMSNorm, L2 clip, message gate mix, sigmoid gate mul, fused `RMSNorm+cast`, residual `add+cast`, in-place cuBLAS `addmm_` LoRA epilogues, fused Liger chunked softcap cross-entropy, and deferred checkpointing of `Inkling2LoopTextModel.message_input` (freeing 24 fp32 `[B, S, 4, 2304]` tensors).

## Result

Measured by Halo's official `scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu` on **1× NVIDIA H100 (80 GB)** (25 steps, 1 discarded warm-up launch per side, 3 interleaved repeats per side, seed 42, base `e4048dd7cbbf`, head `979e84956e70`, all 7 official checks passing on every repeat — `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`):

- **Headline geometric mean throughput (5 points fitted by both sides):** **2,073.3 → 4,066.5 tokens/s/GPU** (**1.961× / +96.13%**, 5/5 outside noise)
- `seq 1k, batch 1`: 1,393.5 → **1,646.2** tok/s/GPU (**1.181×**), peak VRAM 53.6 → **50.0 GiB**
- `seq 1k, largest batch that fits (6)`: 2,359.1 → **6,406.6** tok/s/GPU (**2.716×**), peak VRAM 75.5 → **53.7 GiB** (**-21.8 GiB**)
- `seq 2k, batch 1`: 2,062.3 → **3,297.3** tok/s/GPU (**1.599×**), peak VRAM 58.0 → **50.7 GiB**
- `seq 2k, largest batch that fits (3)`: 2,417.0 → **6,102.3** tok/s/GPU (**2.525×**), peak VRAM 75.5 → **53.7 GiB** (**-21.8 GiB**)
- `seq 4k, batch 1` / `largest batch that fits (1)`: 2,338.3 → **5,240.5** tok/s/GPU (**2.241×**), peak VRAM 66.7 → **52.2 GiB** (**-14.5 GiB**)
- `seq 8k, batch 1`: base OOM → **5,821.9** tok/s/GPU (**unlocked**, 55.2 GiB)
- `seq 16k, batch 1`: base OOM → **5,702.5** tok/s/GPU (**unlocked**, 61.0 GiB)
- `seq 32k, batch 1`: base OOM → **5,092.9** tok/s/GPU (**unlocked**, 72.8 GiB)

Artifact: `competition/artifacts/inkling2-mini-sft-lora-1gpu-h100-result.json`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs **1× H100 (80 GB)** (~2 minutes for one `measure` point; ~90 minutes for the full 12-point `compare.py run`).

## What it builds on

Nothing (all Triton kernels and Halo model patches are original work built on top of `whitecircle/halo` commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f` and Halo's existing Liger cross-entropy dependency).

## Limits

Custom Triton kernels target CUDA bf16/fp16 training and transparently fall back to upstream eager/FlexAttention paths on CPU, fp32, or non-zero attention dropout. Multi-GPU EP paths keep Halo's existing EP layer unchanged while still receiving the attention, SwiGLU, residual, short-conv, RMSNorm, L2Clip, and fused head-loss speedups.

## Acknowledgment

- Rules read and accepted by: @jayasuryajsk, 2026-12-02
