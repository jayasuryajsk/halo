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

We replaced the primary compute, CPU-dispatch, and activation-memory bottlenecks of Halo's Inkling-2 / Inkling-2-Mini training path with custom fused Triton kernels and VRAM-budgeted selective checkpointing (all gated via `HALO_INKLING2_*` flags in `halo/env.py`, zero new dependencies, zero edits to sensitive paths):

- **SM90-tuned Triton FlashAttention (`halo/kernels/inkling2_attention.py`, `halo/models/attention/inkling2_relative_flex.py`):** Native online-softmax FlashAttention supporting compact `[B, H, Q, R]` relative position logits, per-token sinks, sliding window, packed `doc_ids`, zero-sync doc-boundary routing on `<8k` tokens, and direct `[B, S, H_q, D]` output layout (eliminating FlexAttention's compile overhead, transpose copies, and GPU→CPU pipeline stalls).
- **Chunk-1024 Fused Triton Softcap-CE LM Head (`halo/kernels/inkling2_head.py`):** Custom two-pass fused linear + logit softcap + cross-entropy forward & in-place backward Triton kernel replacing Liger's 16-token micro-chunks (`17.0×` faster LM head on 1k tokens, `0.00e+00` loss diff).
- **Fused Triton SoftcappedSwiGLU, Attention Residuals & Single-Node Frozen MoE (`halo/kernels/inkling2_swiglu.py`, `halo/kernels/inkling2_residuals.py`, `halo/kernels/inkling2_moe.py`):** Analytic backward for softcapped SwiGLU, single-pass multi-query HBM loading for `BlockAttentionResidual` / `MessageAttentionResidual`, and single-autograd-node deterministic MoE gather + `grouped_mm` + `SoftcappedSwiGLU` + fp32-accumulated weighted combine eliminating fp32 `[8*S, H]` intermediates and `chunk`-backward concat copies.
- **Fused Elementwise/Conv Ops, Fused QKVRS/QRS LoRA & VRAM-Budgeted Selective Checkpointing (`halo/kernels/inkling2_ops.py`, `halo/models/families/inkling2.py`):** Direct `[B, S, H]` causal short & dynamic convolutions with zero-sync doc isolation, unweighted/dual RMSNorm, L2 clip, message gate mix, sigmoid gate mul, `RMSNorm+cast`, residual `add+cast`, fused QKVRS (`5→1` base GEMM, `4→1` LoRA-A GEMM), fused QRS (`3→1` base GEMM), fused fp32 `MessageGate` dual projection, deferred `message_input` checkpointing, and CUDA-only VRAM-budgeted selective gradient checkpointing (skipping recomputation on `1k–4k` within an `8.5 GiB` safety margin while preserving full checkpointing on `8k–32k`).

## Result

Measured by Halo's official `scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu` on **1× NVIDIA H100 (80 GB)** (25 steps, 1 discarded warm-up launch per side, 3 interleaved repeats per side, seed 42, base `e4048dd7cbbf`, head `8715e9990275`, all 7 official checks passing on every repeat — `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`):

- **Headline geometric mean throughput (5 points fitted by both sides):** **1,975.0 → 4,578.1 tokens/s/GPU** (**2.318× / +131.80%**, 5/5 outside noise)
- `seq 1k, batch 1`: 1,139.3 → **2,216.8** tok/s/GPU (**1.946×**), peak VRAM 53.6 → 65.4 GiB
- `seq 1k, largest batch that fits (6)`: 2,371.1 → **6,676.5** tok/s/GPU (**2.816×**), peak VRAM 75.5 → **69.6 GiB** (**-5.9 GiB**)
- `seq 2k, batch 1`: 1,952.4 → **3,872.1** tok/s/GPU (**1.983×**), peak VRAM 58.0 → 72.4 GiB
- `seq 2k, largest batch that fits (3)`: 2,428.1 → **6,386.9** tok/s/GPU (**2.630×**), peak VRAM 75.5 → **72.2 GiB** (**-3.3 GiB**)
- `seq 4k, batch 1` / `largest batch that fits (1)`: 2,346.7 → **5,494.6** tok/s/GPU (**2.341×**), peak VRAM 66.7 → 70.5 GiB
- `seq 8k, batch 1`: base OOM → **5,841.5** tok/s/GPU (**unlocked**, 55.2 GiB)
- `seq 16k, batch 1`: base OOM → **5,716.4** tok/s/GPU (**unlocked**, 61.0 GiB)
- `seq 32k, batch 1`: base OOM → **5,098.5** tok/s/GPU (**unlocked**, 72.8 GiB)

Artifact: `competition/artifacts/inkling2-mini-sft-lora-1gpu-h100-result.json`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs **1× H100 (80 GB)** (~2 minutes for one `measure` point; ~95 minutes for the full 12-point `compare.py run`).

## What it builds on

Nothing (all Triton kernels and Halo model patches are original work built on top of `whitecircle/halo` commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`).

## Limits

Custom Triton kernels target CUDA bf16/fp16 training and transparently fall back to upstream eager/FlexAttention paths on CPU, fp32, or non-zero attention dropout. Multi-GPU EP paths keep Halo's existing EP layer unchanged while still receiving the attention, SwiGLU, residual, short-conv, RMSNorm, L2Clip, and fused head-loss speedups.

## Acknowledgment

- Rules read and accepted by: @jayasuryajsk, 2026-12-02
