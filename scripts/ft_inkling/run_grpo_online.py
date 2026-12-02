"""Online GPU-Verified GRPO (RLVR) loop powered by Halo + FuSE 26.39B full-parameter updates.

Each round:
1. Generates G=4 candidate Triton/CUDA kernels per problem from disjoint
   ``grpo_problems.jsonl`` (ScalingIntelligence/KernelBench L1+L2) using
   batched generation on GPU.
2. Unloads the generator and verifies + times every candidate in an isolated
   subprocess via ``verifier.verify_candidate`` (AST anti-hack audit + 3-seed
   numerical parity + L2-flushed CUDA-event speedup).
3. Writes non-degenerate rollout groups to FuSE's native GRPO JSONL format
   (``halo/trainers/fuse/data/grpo.py``) and runs full-parameter 26.39B GRPO
   updates via ``scripts/training/fuse_train.py`` (``train.mode: grpo``).
"""

from __future__ import annotations

import argparse
import json
import math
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

from scripts.ft_inkling.eval_kernels import _format_prompt, _generate_batch, _load_model_and_tokenizer
from scripts.ft_inkling.verifier import KernelProblem, build_prompt, verify_candidate


def _load_grpo_problems(path: Path) -> list[KernelProblem]:
    probs: list[KernelProblem] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        d = json.loads(ln)
        probs.append(KernelProblem(**d))
    return probs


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

    # Generate G samples per problem in batches
    all_comps: list[list[str]] = [[] for _ in problems]
    for g_idx in range(group_size):
        for start in range(0, len(problems), batch_size):
            batch_p = prompts[start : start + batch_size]
            outs = _generate_batch(
                model,
                tokenizer,
                batch_p,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.95,
                seed=seed + g_idx * 4099 + start * 17,
            )
            for j, txt in enumerate(outs):
                all_comps[start + j].append(txt)
        print(f"[grpo-gen] group sample {g_idx + 1}/{group_size} done ({time.time() - t0:.1f}s)", flush=True)

    # Free VRAM completely before CUDA subprocess verification/benchmarking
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

    for prob, comps in zip(problems, all_comps, strict=True):
        group_rewards: list[float] = []
        for comp in comps:
            vr = verify_candidate(prob, comp, timeout_s=timeout_s, benchmark=True, warmup=5, iters=15)
            n_total += 1
            n_compiled += int(vr.compiled)
            n_correct += int(vr.correct)
            n_fast1 += int(vr.fast_1)
            group_rewards.append(vr.reward)
            rewards_all.append(vr.reward)
            if vr.correct and vr.speedup > 0:
                speedups_correct.append(vr.speedup)

        # Keep groups with non-zero variance so GRPO advantages carry learning signal
        r_min, r_max = min(group_rewards), max(group_rewards)
        if r_max - r_min > 1e-4:
            records.append(
                {
                    "messages": build_prompt(prob),
                    "completions": comps,
                    "rewards": group_rewards,
                    "problem_id": prob.problem_id,
                }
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
    print(f"[grpo-verify] {json.dumps(stats)}", flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Online GPU-verified GRPO trainer using Halo + FuSE")
    ap.add_argument("--model", required=True, help="Starting HF checkpoint path (e.g. gen1_fuse_sft/hf)")
    ap.add_argument("--problems", required=True, help="Path to grpo_problems.jsonl")
    ap.add_argument("--output-dir", required=True, help="Output directory for rounds & final HF export")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--problems-per-round", type=int, default=24)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--steps-per-round", type=int, default=12)
    ap.add_argument("--chunk-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    all_problems = _load_grpo_problems(Path(args.problems))
    rng = random.Random(args.seed)

    cur_model = args.model
    history: list[dict[str, Any]] = []

    for r_idx in range(1, args.rounds + 1):
        round_dir = out_root / f"round_{r_idx}"
        round_dir.mkdir(parents=True, exist_ok=True)
        chosen = rng.sample(all_problems, min(args.problems_per_round, len(all_problems)))
        rollout_jsonl = round_dir / "rollouts.jsonl"

        print(f"\n=== GRPO ROUND {r_idx}/{args.rounds} (model={cur_model}) ===", flush=True)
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
                "chunks_per_step": 1,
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
        subprocess.run(["python", "scripts/training/fuse_train.py", "train", str(cfg_path)], check=True)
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
    print("\n=== GRPO COMPLETE ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
