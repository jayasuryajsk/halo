"""Online GPU-Verified GRPO (RLVR) loop powered by Halo + FuSE v1 (26.39B full-parameter).

Key design choices for maximum on-policy RLVR gain on Inkling-2-Mini:
1. Exact token-ID rollouts (``prompt_ids`` + ``completions: [[int, ...]]``):
   preserves Inkling-2-Mini's native ``<|thought|>`` reasoning tokens with ZERO
   re-tokenization drift in FuSE's GRPO trainer (``halo/trainers/fuse/data/grpo.py``).
2. Runs directly on **FuSE v1** (``FUSE_RSI_KERNELS=1``), using Gen 1's own
   model-written verified Triton kernels inside its own trainer!
3. Trains on our strictly disjoint 60-op stateless GPU kernel training bank
   (``train_kernel_problems.py``) + optional KernelBench L1/L2 ops — 0% overlap
   with the 50 held-out evaluation problems or 4 FuSE RSI targets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ft_inkling.eval_kernels import _format_prompt, _load_model_and_tokenizer
from scripts.ft_inkling.train_kernel_problems import TRAIN_KERNEL_PROBLEMS
from scripts.ft_inkling.verifier import KernelProblem, build_prompt, verify_candidate


@torch.no_grad()
def _generate_batch_with_ids(
    model,
    tokenizer,
    prompts: list[str],
    *,
    max_new_tokens: int = 2048,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
) -> tuple[list[list[int]], list[list[int]], list[str]]:
    """Return exact (prompt_ids_unpadded, completion_ids_trimmed, completion_text)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    prompt_len = enc["input_ids"].shape[1]
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    out_ids = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0.0,
        temperature=temperature if temperature > 0.0 else None,
        top_p=top_p if temperature > 0.0 else None,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
        use_cache=True,
    )

    prompt_id_lists: list[list[int]] = []
    comp_id_lists: list[list[int]] = []
    comp_texts: list[str] = []

    for i in range(len(prompts)):
        # Strip left padding from prompt_ids using attention_mask
        mask_i = enc["attention_mask"][i].bool()
        p_ids = enc["input_ids"][i][mask_i].tolist()
        raw_c = out_ids[i, prompt_len:].tolist()
        # Trim trailing pad tokens after first EOS
        trimmed: list[int] = []
        for tok in raw_c:
            trimmed.append(tok)
            if tok == eos_id:
                break
        while trimmed and trimmed[-1] == pad_id and pad_id != eos_id:
            trimmed.pop()
        prompt_id_lists.append(p_ids)
        comp_id_lists.append(trimmed)
        comp_texts.append(tokenizer.decode(trimmed, skip_special_tokens=True))

    return prompt_id_lists, comp_id_lists, comp_texts


def _run_rollout_round(
    model_path: str,
    problems: list[KernelProblem],
    *,
    group_size: int,
    batch_size: int,
    temperature: float,
    max_new_tokens: int,
    reasoning_effort: str,
    timeout_s: float,
    seed: int,
    out_jsonl: Path,
) -> dict[str, Any]:
    t0 = time.time()
    model, tokenizer = _load_model_and_tokenizer(model_path)
    prompts = [_format_prompt(tokenizer, build_prompt(p), reasoning_effort) for p in problems]

    prompt_ids_per_prob: list[list[int]] = [[] for _ in problems]
    comp_ids_per_prob: list[list[list[int]]] = [[] for _ in problems]
    comp_txt_per_prob: list[list[str]] = [[] for _ in problems]

    for g_idx in range(group_size):
        for start in range(0, len(problems), batch_size):
            batch_p = prompts[start : start + batch_size]
            p_ids_b, c_ids_b, c_txt_b = _generate_batch_with_ids(
                model,
                tokenizer,
                batch_p,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.95,
                seed=seed + g_idx * 4099 + start * 17,
            )
            for j in range(len(batch_p)):
                prompt_ids_per_prob[start + j] = p_ids_b[j]
                comp_ids_per_prob[start + j].append(c_ids_b[j])
                comp_txt_per_prob[start + j].append(c_txt_b[j])
        print(f"[grpo-gen] sample {g_idx + 1}/{group_size} done ({time.time() - t0:.1f}s)", flush=True)

    # Free GPU memory completely before running isolated CUDA verification/benchmarking
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    records: list[dict[str, Any]] = []
    n_total = 0
    n_compiled = 0
    n_correct = 0
    n_fast1 = 0
    rewards_all: list[float] = []
    speedups_correct: list[float] = []

    for idx, (prob, p_ids, c_ids_list, c_txt_list) in enumerate(
        zip(problems, prompt_ids_per_prob, comp_ids_per_prob, comp_txt_per_prob, strict=True), 1
    ):
        group_rewards: list[float] = []
        for comp_txt in c_txt_list:
            vr = verify_candidate(prob, comp_txt, timeout_s=timeout_s, benchmark=True, warmup=5, iters=15)
            n_total += 1
            n_compiled += int(vr.compiled)
            n_correct += int(vr.correct)
            n_fast1 += int(vr.fast_1)
            group_rewards.append(vr.reward)
            rewards_all.append(vr.reward)
            if vr.correct and vr.speedup > 0:
                speedups_correct.append(vr.speedup)

        r_min, r_max = min(group_rewards), max(group_rewards)
        if r_max - r_min > 1e-4:
            records.append(
                {
                    "prompt_ids": p_ids,
                    "completions": c_ids_list,
                    "rewards": group_rewards,
                    "problem_id": prob.problem_id,
                }
            )
        if idx % 8 == 0 or idx == len(problems):
            print(
                f"[grpo-verify] {idx}/{len(problems)} probs | compile={100*n_compiled/max(1,n_total):.1f}% "
                f"correct={100*n_correct/max(1,n_total):.1f}% fast1={100*n_fast1/max(1,n_total):.1f}% "
                f"active_groups={len(records)} ({time.time()-t0:.0f}s)",
                flush=True,
            )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text(
        "\n".join(json.dumps(r) for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )

    geomean = (
        math.exp(sum(math.log(s) for s in speedups_correct) / len(speedups_correct))
        if speedups_correct
        else 0.0
    )
    stats = {
        "rollouts": n_total,
        "active_groups": len(records),
        "total_groups": len(problems),
        "compile_pct": round(100.0 * n_compiled / max(1, n_total), 2),
        "correct_pct": round(100.0 * n_correct / max(1, n_total), 2),
        "fast_1_pct": round(100.0 * n_fast1 / max(1, n_total), 2),
        "mean_reward": round(sum(rewards_all) / max(1, n_total), 4),
        "geomean_speedup_correct": round(geomean, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[grpo-round-summary] {json.dumps(stats)}", flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Online GPU-verified GRPO trainer using Halo + FuSE v1")
    ap.add_argument("--model", required=True, help="Starting HF checkpoint path")
    ap.add_argument("--output-dir", required=True, help="Output directory for rounds & final HF export")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--problems-per-round", type=int, default=28)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=28)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--steps-per-round", type=int, default=14)
    ap.add_argument("--chunk-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=25.0)
    args = ap.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    all_problems = list(TRAIN_KERNEL_PROBLEMS)
    rng = random.Random(args.seed)

    # Explicitly run FuSE v1 (powered by Gen 1's own verified Triton RSI kernels!)
    env = os.environ.copy()
    env["FUSE_RSI_KERNELS"] = "1"

    cur_model = args.model
    history: list[dict[str, Any]] = []

    for r_idx in range(1, args.rounds + 1):
        round_dir = out_root / f"round_{r_idx}"
        round_dir.mkdir(parents=True, exist_ok=True)
        chosen = rng.sample(all_problems, min(args.problems_per_round, len(all_problems)))
        rollout_jsonl = round_dir / "rollouts.jsonl"

        print(f"\n=== ONLINE GRPO ROUND {r_idx}/{args.rounds} (model={cur_model}) ===", flush=True)
        r_stats = _run_rollout_round(
            cur_model,
            chosen,
            group_size=args.group_size,
            batch_size=args.batch_size,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            reasoning_effort=args.reasoning_effort,
            timeout_s=args.timeout,
            seed=args.seed + r_idx * 1000,
            out_jsonl=rollout_jsonl,
        )
        if r_stats["active_groups"] == 0:
            print(f"[grpo] Round {r_idx}: 0 active variance groups, skipping update.", flush=True)
            history.append({"round": r_idx, "rollout": r_stats, "updated": False})
            continue

        fuse_out = round_dir / "fuse_run"
        grpo_cfg = {
            "model": {
                "path": cur_model,
                "dtype": "bfloat16",
                "device_map": "cuda:0",
                "attn_implementation": "eager",
                "trust_remote_code": True,
            },
            "data": {
                "train": str(rollout_jsonl),
                "max_length": args.chunk_tokens,
                "chunk_tokens": args.chunk_tokens,
                "buckets": [args.chunk_tokens],
                "pack": True,
            },
            "train": {
                "output_dir": str(fuse_out),
                "mode": "grpo",
                "steps": args.steps_per_round,
                "chunks_per_step": 2,
                "lr": args.lr,
                "schedule": "cosine",
                "warmup_steps": 2,
                "min_lr_ratio": 0.2,
                "weight_decay": 0.0,
                "clip_norm": 1.0,
                "update_clip": 1.0,
                "stochastic_rounding": True,
                "train_io": True,
                "clip_eps_low": 0.2,
                "clip_eps_high": 0.2,
                "kl_beta": args.kl_beta,
                "group_size": args.group_size,
                "eval_every": 0,
                "save_every": 0,
                "resume": False,
                "seed": args.seed + r_idx,
                "usd_per_hour": 6.25,
                "export_at_end": True,
            },
            "engine": {
                "devices": "auto",
                "overlap": True,
                "head_chunk_tokens": 2048,
                "compute_dtype": "bfloat16",
                "use_triton": True,
                "resident_layers": "auto",
                "fast_kernels": True,
            },
            "export": {
                "dtype": "bfloat16",
                "shard_gib": 5.0,
            },
        }
        cfg_path = round_dir / "fuse_grpo.yaml"
        cfg_path.write_text(yaml.safe_dump(grpo_cfg, sort_keys=False), encoding="utf-8")
        t_upd = time.time()
        subprocess.run(["python", "scripts/training/fuse_train.py", "train", str(cfg_path)], check=True, env=env)
        exported_hf = fuse_out / "final"
        if not exported_hf.exists():
            exported_hf = fuse_out / "hf"
        cur_model = str(exported_hf)
        history.append(
            {
                "round": r_idx,
                "rollout": r_stats,
                "updated": True,
                "update_elapsed_s": round(time.time() - t_upd, 1),
                "exported_hf": cur_model,
            }
        )

    summary = {"final_model": cur_model, "rounds": history}
    (out_root / "grpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ONLINE GRPO COMPLETE ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
