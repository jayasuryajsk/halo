"""Matched Stock Halo Attention-LoRA (7.7M = 0.03%) Control Trainer for ft-inkling.

Trains Stock Halo's official Inkling-2-Mini 1-GPU LoRA recipe (r=16 on text-tower
attention projections, all 128 MoE experts frozen) on the EXACT same GPU-verified
winning traces (``winners_messages.jsonl``) used to train Halo + FuSE Full-Param
(26.39B = 100%), enabling a strictly apples-to-apples ablation.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml


def main() -> int:
    ap = argparse.ArgumentParser(description="Train matched Stock Halo LoRA control on verified RLVR winners")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--winners-messages", required=True, help="Path to winners_messages.jsonl (chat messages)")
    ap.add_argument("--output-dir", required=True, help="Directory to save final LoRA adapter")
    ap.add_argument("--steps", type=int, default=24, help="Optimizer steps (matched to FuSE RLVR token budget)")
    ap.add_argument("--grad-accum", type=int, default=2, help="Packed 8k rows per step (matched to FuSE chunks_per_step)")
    ap.add_argument("--lr", type=float, default=1e-4, help="Official Halo LoRA r=16 learning rate")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Exact official examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml architecture & LoRA targets
    cfg = {
        "model_name_or_path": args.model,
        "pad_token": "<|endoftext|>",
        "moe_balancing": "none",
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_target_modules": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        "dataset": [str(Path(args.winners_messages).resolve())],
        "conversation_field": "messages",
        "assistant_message_template": "<|message_model|>",
        "test_size": 0.02,
        "dataset_num_proc": 8,
        "packing": True,
        "max_length": 8192,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": args.grad_accum,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(1, args.steps // 8),
        "max_steps": args.steps,
        "seed": args.seed,
        "output_dir": str(out_dir),
        "overwrite_output_dir": True,
        "save_strategy": "steps",
        "save_steps": args.steps,
        "save_total_limit": 1,
        "eval_strategy": "no",
        "logging_steps": 1,
        "report_to": "none",
    }

    with tempfile.TemporaryDirectory(prefix="halo_lora_ctrl_") as tmp:
        cfg_path = Path(tmp) / "lora_ctrl.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"[lora-ctrl] Launching Stock Halo LoRA (r=16, 7.7M params) for {args.steps} steps on {args.winners_messages}", flush=True)
        subprocess.run([sys.executable, "scripts/training/sft.py", str(cfg_path)], check=True)

    summary = {
        "model": args.model,
        "winners_messages": str(args.winners_messages),
        "output_dir": str(out_dir),
        "checkpoint": str(out_dir / f"checkpoint-{args.steps}"),
        "steps": args.steps,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "lora_control_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[lora-ctrl] Complete: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
