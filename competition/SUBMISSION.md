# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @jayasuryajsk
- Branch of the public fork that holds the final code: work
- Writeup: https://huggingface.co/spaces/jayasuryajsk/halo-opt-inkling

## What changed and why

We eliminated the primary compute, launch-overhead, and activation-memory bottlenecks of Halo's Inkling-2 / Inkling-2-Mini SFT LoRA path with custom Triton kernels, full-step CUDA Graphs, and token-scaled selective checkpointing (all toggled via `HALO_INKLING2_*` env flags in `halo/env.py`, zero new dependencies, zero edits to `.github/sensitive-paths` or `scripts/benchmarks/reference/*`):

- **Triton FlashAttention (`halo/kernels/inkling2_attention.py`, `halo/models/attention/inkling2_relative_flex.py`):** Native online-softmax FlashAttention supporting compact `[B, H, Q, R]` relative-position logits, per-token sinks, sliding window, doc-bounded KV loops, zero-sync packed `doc_ids` routing, and direct `[B, S, H_q, D]` layout.
- **Aligned Chunk-1024 Softcap-CE LM Head (`halo/kernels/inkling2_head.py`):** Two-pass fused linear + logit softcap + cross-entropy forward/in-place-backward Triton kernel with 64-element stride padding and `V_main` + 2-column tail splitting on `V=200,058` to stay on 16-byte-aligned Tensor Core GEMMs.
- **Single-Node Fused Frozen MoE, 3-Launch Sort & Contiguous Residuals (`halo/kernels/inkling2_moe.py`, `halo/kernels/moe_route_sort.py`, `halo/kernels/inkling2_swiglu.py`, `halo/kernels/inkling2_residuals.py`, `halo/distributed/expert_parallel/families/inkling2.py`):** 3-launch Triton counting-sort routing, single-autograd-node fused gather + `grouped_mm` + analytic `SoftcappedSwiGLU` + fp32-accumulated combine wired into `EPInkling2MoELayer`, plus single-pass contiguous `BlockAttentionResidual` / `MessageAttentionResidual`.
- **Fused Ops, 8->1 QKVRSGKVw, Token-Scaled Selective GC & Full-Step CUDA Graphs (`halo/kernels/inkling2_ops.py`, `halo/models/families/inkling2.py`):** `FusedFrozenMessageGate`, direct `[B, S, H]` doc-isolated short/dynamic convolutions, fused norms/gates, `QKVRSGKVw` base + LoRA-A projection fusion, deferred `message_input` checkpointing, per-layer-type token-scaled VRAM-budgeted selective checkpointing, and paired forward/backward full-step CUDA Graph capture/replay sharing one memory pool.

## Result

Measured with Halo's official `scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu` on **1× NVIDIA RTX PRO 6000 Blackwell (`RTX 6000 PRO`)** (25 steps, 1 discarded warm-up launch per side, 3 interleaved repeats per side, seed 42, base `bbf5821241d1`, head `1176e43183a8`, all 7 official checks passing on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`):

- **Headline geometric mean throughput (7 points fitted by both sides):** **1,509.0 → 3,870.8 tokens/s/GPU** (**2.5651× / +156.51%**, 7/7 outside noise)
- `seq 1k, batch 1`: 1,206.5 → **2,262.9** tok/s/GPU, peak VRAM 53.6 → 61.2 GiB
- `seq 1k, largest batch that fits (8)`: 1,532.5 → **4,830.8** tok/s/GPU, peak VRAM 84.2 → **80.0 GiB**
- `seq 2k, batch 1`: 1,553.9 → **3,489.6** tok/s/GPU, peak VRAM 58.0 → 68.3 GiB
- `seq 2k, largest batch that fits (5)`: 1,535.6 → **4,229.9** tok/s/GPU, peak VRAM 92.9 → **55.3 GiB**
- `seq 4k, batch 1`: 1,603.1 → **4,330.8** tok/s/GPU, peak VRAM 66.7 → 83.1 GiB
- `seq 4k, largest batch that fits (2)`: 1,593.9 → **4,392.5** tok/s/GPU, peak VRAM 84.2 → **78.2 GiB**
- `seq 8k, batch 1` / `largest batch that fits (1)`: 1,580.6 → **4,242.1** tok/s/GPU, peak VRAM 84.2 → **78.2 GiB**
- `seq 16k, batch 1` / `largest batch that fits (1)`: base OOM → fits on head (peak VRAM **58.9 GiB**)
- `seq 32k, batch 1` / `largest batch that fits (1)`: base OOM → fits on head (peak VRAM **68.5 GiB**)

Artifact: `competition/artifacts/inkling2-mini-sft-lora-1gpu-rtx6000pro-result.json`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs **1× `RTX 6000 PRO`** (~5 minutes from cold cache including model download and data build; ~85 minutes for the full 12-point `compare.py run --base bbf5821241d16218737b36fe9dba915892a99ee0`).

## What it builds on

Nothing (all custom Triton kernels, fused autograd operators, selective checkpointing planner, and CUDA Graph wrapper are original work built on top of `whitecircle/halo` commit `bbf5821241d16218737b36fe9dba915892a99ee0`).

## Limits

Custom Triton kernels target CUDA bf16/fp16 training and transparently fall back to upstream eager/FlexAttention on CPU, fp32, or non-zero attention dropout. Full-step CUDA Graph capture targets static-shape adapter training (≤128M trainable params, zero dropout) and falls back cleanly to eager fused execution otherwise. Multi-GPU EP>1 runs keep Halo's DeepEP dispatch unchanged while benefiting from the attention, SwiGLU, residual, short-conv, RMSNorm, L2Clip, and aligned LM-head kernels.

## Acknowledgment

- Rules read and accepted by: @jayasuryajsk, 2026-12-02
