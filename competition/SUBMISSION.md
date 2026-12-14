# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: none
- Team lead: @jayasuryajsk
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

Stock `thinkingmachines/Inkling-2-Mini` runs `loop_num_passes=3` recurrent latent passes per token, but collapses when pushed to deeper passes (`p=4..6`) and struggles under zero-CoT (`reasoning_effort="none"`). We extended Halo's 1-GPU full-parameter streaming trainer (`halo/trainers/fuse/`) with dynamic per-step loop-pass switching (`Inkling2LoopAdapter.set_loop_passes`, `StreamEngine.set_loop_passes`) and built a pure CoT-to-latent-loop soft-logit self-distillation pipeline (`scripts/ft_inkling/build_self_distill_cache.py`, `scripts/ft_inkling/run_deeploop_v2_distill.py`). Stock `Inkling-2-Mini` generates its own verified verbal CoT rollouts on bare prompts (zero external teacher models, zero external solution labels); we strip the verbal thinking prefix, cache exact Top-16 + tail next-token distributions (943 self-distilled rows + 240 `ultrachat_200k` general replay rows), and fine-tune all 26.39B parameters (all 128 MoE experts) on 1x H200 in 36.7 minutes across a progressive loop curriculum (`k={3,4} -> {3,4,5} -> {3,4,5,6}`) with function-space replay (`replay_weight=0.25`). The resulting checkpoint (`jayasuryajsk/inkling-2-mini-deeploop-v2`) scales upward with deeper latent loops instead of collapsing, cuts zero-CoT output tokens by 9.44x, and ships with a 4-KB early-exit halting gate.

## Result

- Headline: **12.41% -> 30.83% (+18.42 pts / 2.48x)** zero-CoT composite accuracy (`percent`, 3-seed mean across seeds 42, 43, 44).
- Conditions: `thinkingmachines/Inkling-2-Mini` (`rev fcd43a4241eb`) vs `jayasuryajsk/inkling-2-mini-deeploop-v2` (BF16); full-parameter 26.39B training on 1x NVIDIA H200 (36.7 min, seed=42); clean-room paired 3-seed evaluation on 1x NVIDIA A100-SXM4-80GB (`seeds=42, 43, 44`, `reasoning_effort=none`, OOD greedy `p=3..6` `n=120/seed`, `MATH-500` `n=36` + `LiveBench/reasoning` `n=24` at `p=3` `T=0.2`, held-out `Nemotron-SFT-Agentic-v4` `n=40` at `p=3,6` `T=0.2`).
- Composite headline (3-suite mean, 3 seeds): `12.41% -> 30.83%`
- OOD procedural loop scaling mean (`p=3..6`, `n=120 x 3`): `8.05% -> 26.11%` (`p=3: 12.50% -> 25.28%`; `p=4: 6.39% -> 26.11%`; `p=5: 3.89% -> 27.22%`; `p=6: 9.45% -> 25.84%`)
- Unseen real reasoning combined (`MATH-500 + LiveBench`, `p=3`, `n=60`): `16.67% -> 28.89%` (`MATH-500: 23.15% -> 37.96%`; `LiveBench/reasoning: 6.94% -> 15.28%`; mean output tokens: `137.2 -> 14.53`)
- Held-out multi-turn tool-calling exact match (`n=40`): `p=3: 25.00% -> 32.50%`; `p=6: 12.50% -> 37.50%` (schema parsed at `p=6: 41.67% -> 97.50%`)
- Per-seed composite headline: `seed=42: 12.64% -> 32.50%`; `seed=43: 12.29% -> 31.25%`; `seed=44: 12.29% -> 28.75%`

## How to reproduce

```bash
python scripts/ft_inkling/eval_deeploop.py --model jayasuryajsk/inkling-2-mini-deeploop-v2 --seed 42
```

Needs 1 GPU (`H200` for training reproduction in ~37 minutes and eval in ~10–16 minutes; evaluated cleanly on `1x A100-SXM4-80GB` in ~16 minutes per seed). Run the same command on `--model thinkingmachines/Inkling-2-Mini` across `--seed 42`, `43`, `44` for the 3-seed baseline comparison. Full training and dataset commands are in `competition/submission.yaml` and the public writeup (`https://huggingface.co/spaces/jayasuryajsk/halo-ft-inkling-deeploop`).

## What it builds on

- `whitecircle/halo` (`competition` branch, `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`)
- `thinkingmachines/Inkling-2-Mini` (`rev fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`)
- Bare prompts only from `bigcode/bigcodebench`, `likaixin/TACO-verified`, `nvidia/Nemotron-SFT-Agentic-v4` (rows >= 500; first 40 turns held out for eval), and `HuggingFaceH4/ultrachat_200k` (240 bare prompts for general replay); zero external teacher models or external solution labels.

## Limits

Optimizes zero-CoT (`reasoning_effort="none"`) multi-pass latent reasoning (`k=3..6`); enabling verbal CoT (`effort="low"`) still helps on harder Olympiad-level math. OOD loop accuracy peaks at `p=5` (`27.22%`) and edges slightly down at `p=6` (`25.84%`). Trained for 180 steps on 943 self-distilled examples + 240 replay rows; scaling the self-distillation cache to 10k+ rows is a direct next step.

## Acknowledgment

- Rules read and accepted by: @jayasuryajsk, 2026-12-02
