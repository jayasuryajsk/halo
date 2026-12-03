"""Stage 1 Full-Parameter 26.39B Reasoning-SFT Trainer on Halo + FuSE v1.

Trains all 26.39B parameters (100%, including all 128 MoE experts) of Inkling-2-Mini
on our zero-contamination, native `<|content_thinking|>` GPU Kernel Reasoning-SFT
dataset (CUDA C++ KernelZero + Triton-Think + KernelBook + H200-verified winners +
general reasoning anchor) using FuSE v1 (`FUSE_RSI_KERNELS=1`) on 1x H200, then
exports and uploads the checkpoint directly to a private Hugging Face repo.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Stage 1 Full-Parameter 26.39B Reasoning-SFT on Halo + FuSE v1")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--train-tok", required=True, help="Path to sft_train_tok.jsonl")
    ap.add_argument("--val-tok", default="", help="Optional path to sft_val_tok.jsonl")
    ap.add_argument("--local-out", default="/tmp/fuse_reasoning_sft", help="Local NVMe dir for FuSE export")
    ap.add_argument("--report-out", required=True, help="JSON summary output path in /outputs/reports/")
    ap.add_argument("--hub-repo", default="", help="Optional private HF model repo to upload exported final/")
    ap.add_argument("--steps", type=int, default=260, help="Optimizer steps (~2 epochs at 32k tokens/step)")
    ap.add_argument("--chunks-per-step", type=int, default=4, help="4 x 8192 = 32,768 tokens/step")
    ap.add_argument("--lr", type=float, default=8e-6)
    ap.add_argument("--rsi-version", type=int, default=1, choices=(0, 1, 2))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    local_out = Path(args.local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    cfg: dict = {
        "model": {
            "path": args.model,
            "dtype": "bfloat16",
            "device_map": "cuda:0",
            "attn_implementation": "eager",
            "trust_remote_code": True,
        },
        "data": {
            "train": str(args.train_tok),
            "max_length": 8192,
            "chunk_tokens": 8192,
            "buckets": [8192],
            "pack": True,
        },
        "train": {
            "output_dir": str(local_out),
            "mode": "sft",
            "steps": args.steps,
            "chunks_per_step": args.chunks_per_step,
            "lr": args.lr,
            "schedule": "cosine",
            "warmup_steps": max(8, args.steps // 15),
            "min_lr_ratio": 0.1,
            "weight_decay": 0.01,
            "clip_norm": 1.0,
            "update_clip": 1.0,
            "stochastic_rounding": True,
            "train_io": True,
            "eval_every": 50 if args.val_tok else 0,
            "save_every": 0,
            "resume": False,
            "seed": args.seed,
            "usd_per_hour": 5.00,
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
            "shard_gib": 4.0,
        },
    }
    if args.val_tok and Path(args.val_tok).exists():
        cfg["data"]["eval"] = str(args.val_tok)

    cfg_path = local_out / "fuse_reasoning_sft.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    env = os.environ.copy()
    env["FUSE_RSI_KERNELS"] = str(args.rsi_version)
    t0 = time.time()
    print(f"[reasoning-sft] Starting 26.39B FuSE v{args.rsi_version} SFT: steps={args.steps}, lr={args.lr}", flush=True)
    subprocess.run([sys.executable, "scripts/training/fuse_train.py", "train", str(cfg_path)], check=True, env=env)
    train_s = round(time.time() - t0, 1)

    exported = local_out / "final"
    if not exported.exists():
        exported = local_out / "hf"

    if args.hub_repo:
        from huggingface_hub import HfApi

        print(f"[reasoning-sft] Uploading {exported} -> {args.hub_repo}...", flush=True)
        HfApi().upload_folder(
            folder_path=str(exported),
            repo_id=args.hub_repo,
            repo_type="model",
            commit_message=f"Stage 1 Full-Param 26.39B Reasoning-SFT on FuSE v{args.rsi_version} ({args.steps} steps, lr={args.lr})",
        )
        print(f"[reasoning-sft] Upload to {args.hub_repo} complete!", flush=True)

    summary = {
        "model": args.model,
        "train_tok": args.train_tok,
        "steps": args.steps,
        "chunks_per_step": args.chunks_per_step,
        "lr": args.lr,
        "rsi_version": args.rsi_version,
        "train_elapsed_s": train_s,
        "exported": str(exported),
        "hub_repo": args.hub_repo,
    }
    rep = Path(args.report_out)
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[reasoning-sft] Summary saved to {rep}: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
