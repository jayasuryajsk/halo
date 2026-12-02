"""Same-container 3-generation FuSE RSI A/B benchmark (FuSE v0 vs v1 vs v2) on 1x H200/B200.

Runs exact apples-to-apples full-parameter 26.39B training steps of Inkling-2-Mini
with identical data, seed, and hardware across:
  - FuSE v0 (FUSE_RSI_KERNELS=0): baseline FuSE (PyTorch EMA/dequant + 1D-grid Triton)
  - FuSE v1 (FUSE_RSI_KERNELS=1): Gen 1 model-written Triton kernels
  - FuSE v2 (FUSE_RSI_KERNELS=2): Gen 2 model-written 3D-grid 2D-tiled Triton kernels

Records step time, optimizer stats/apply breakdown, tokens/sec, peak VRAM, and
5-step loss parity into a single JSON report.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

_STEP_RE = re.compile(
    r"step\s+(?P<step>\d+)/(?P<total>\d+)\s+loss=(?P<loss>[0-9.]+).*?"
    r"step_s=(?P<step_s>[0-9.]+).*?(?:tok/s=(?P<tps>[0-9.]+))?"
)
_PEAK_RE = re.compile(r"peak_gib=(?P<peak>[0-9.]+)|peak_mem[=:]\s*(?P<peak2>[0-9.]+)")


def _make_synth_jsonl(path: Path, n_rows: int = 32, seq_len: int = 2048) -> None:
    """Deterministic synthetic token dataset for apples-to-apples speed/parity A/B."""
    rows = []
    for i in range(n_rows):
        ids = [((i * 131 + j * 17) % 30000) + 100 for j in range(seq_len)]
        labels = [-100] * 64 + ids[64:]
        rows.append(json.dumps({"input_ids": ids, "labels": labels}))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _run_one_version(
    model_path: str,
    data_path: Path,
    version: int,
    *,
    steps: int,
    chunk_tokens: int,
    chunks_per_step: int,
    seed: int,
    work_dir: Path,
) -> dict[str, Any]:
    run_dir = work_dir / f"fuse_v{version}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model": {
            "path": model_path,
            "dtype": "bfloat16",
            "device_map": "cuda:0",
            "attn_implementation": "eager",
            "trust_remote_code": True,
        },
        "data": {
            "train": str(data_path),
            "max_length": chunk_tokens,
            "chunk_tokens": chunk_tokens,
            "buckets": [chunk_tokens],
            "pack": True,
        },
        "train": {
            "output_dir": str(run_dir / "out"),
            "mode": "sft",
            "steps": steps,
            "chunks_per_step": chunks_per_step,
            "lr": 1e-5,
            "schedule": "cosine",
            "warmup_steps": 1,
            "min_lr_ratio": 0.1,
            "weight_decay": 0.01,
            "clip_norm": 1.0,
            "update_clip": 1.0,
            "stochastic_rounding": True,
            "train_io": True,
            "eval_every": 0,
            "save_every": 0,
            "resume": False,
            "seed": seed,
            "export_at_end": False,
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
    }
    cfg_path = run_dir / "bench.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    env = os.environ.copy()
    env["FUSE_RSI_KERNELS"] = str(version)
    env["PYTHONUNBUFFERED"] = "1"

    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "scripts/training/fuse_train.py", "train", str(cfg_path)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    elapsed_s = round(time.time() - t0, 2)
    combined = proc.stdout + "\n" + proc.stderr
    (run_dir / "run.log").write_text(combined, encoding="utf-8")

    # Parse metrics.jsonl written by FuSE if present, else parse stdout
    metrics_file = run_dir / "out" / "metrics.jsonl"
    step_records: list[dict[str, Any]] = []
    if metrics_file.exists():
        for line in metrics_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                step_records.append(json.loads(line))

    # Drop step 1 (JIT warmup) when computing steady-state median/mean step time
    steady = step_records[1:] if len(step_records) > 1 else step_records
    losses = [float(r["loss"]) for r in step_records if "loss" in r]
    step_times = [float(r.get("step_s", r.get("step_time_s", 0.0))) for r in steady if r.get("step_s") or r.get("step_time_s")]
    opt_stats = [float(r["update_stats_s"]) for r in steady if "update_stats_s" in r]
    opt_apply = [float(r["update_apply_s"]) for r in steady if "update_apply_s" in r]
    peaks = [float(r["peak_gib"]) for r in step_records if "peak_gib" in r]

    mean_step_s = sum(step_times) / len(step_times) if step_times else 0.0
    tokens_per_step = chunk_tokens * chunks_per_step
    tok_per_s = (tokens_per_step / mean_step_s) if mean_step_s > 0 else 0.0

    summary = {
        "version": f"FuSE v{version}",
        "fuse_rsi_kernels": version,
        "steps": steps,
        "tokens_per_step": tokens_per_step,
        "mean_steady_step_s": round(mean_step_s, 4),
        "tok_per_s": round(tok_per_s, 1),
        "mean_update_stats_s": round(sum(opt_stats) / len(opt_stats), 4) if opt_stats else None,
        "mean_update_apply_s": round(sum(opt_apply) / len(opt_apply), 4) if opt_apply else None,
        "peak_gib": round(max(peaks), 2) if peaks else None,
        "losses": [round(x, 5) for x in losses],
        "wall_elapsed_s": elapsed_s,
    }
    print(f"[bench-ab] {json.dumps(summary)}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="3-way FuSE v0 vs v1 vs v2 A/B benchmark")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--chunk-tokens", type=int, default=8192)
    ap.add_argument("--chunks-per-step", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--versions", default="0,1,2", help="Comma-separated FUSE_RSI_KERNELS versions")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    versions = [int(v.strip()) for v in args.versions.split(",") if v.strip()]
    with tempfile.TemporaryDirectory(prefix="fuse_rsi_ab_") as tmp:
        work = Path(tmp)
        data_path = work / "synth_ab.jsonl"
        _make_synth_jsonl(data_path, n_rows=max(32, args.steps * args.chunks_per_step * 4))

        results: dict[str, Any] = {}
        for v in versions:
            print(f"\n=== Running FuSE v{v} (FUSE_RSI_KERNELS={v}) ===", flush=True)
            results[f"v{v}"] = _run_one_version(
                args.model,
                data_path,
                v,
                steps=args.steps,
                chunk_tokens=args.chunk_tokens,
                chunks_per_step=args.chunks_per_step,
                seed=args.seed,
                work_dir=work,
            )

    comparisons: dict[str, Any] = {}
    if "v0" in results and results["v0"]["mean_steady_step_s"] > 0:
        v0 = results["v0"]
        for k, rv in results.items():
            if k == "v0" or rv["mean_steady_step_s"] <= 0:
                continue
            sp = v0["mean_steady_step_s"] / rv["mean_steady_step_s"]
            max_loss_diff = (
                max(abs(a - b) for a, b in zip(v0["losses"], rv["losses"]))
                if v0["losses"] and rv["losses"]
                else None
            )
            vram_saved = (
                round(v0["peak_gib"] - rv["peak_gib"], 2)
                if v0["peak_gib"] is not None and rv["peak_gib"] is not None
                else None
            )
            comparisons[f"v0_to_{k}"] = {
                "step_speedup": round(sp, 4),
                "step_gain_pct": round((sp - 1.0) * 100.0, 2),
                "vram_saved_gib": vram_saved,
                "max_loss_diff": round(max_loss_diff, 5) if max_loss_diff is not None else None,
            }

    out_report = {
        "model": args.model,
        "steps": args.steps,
        "chunk_tokens": args.chunk_tokens,
        "chunks_per_step": args.chunks_per_step,
        "results": results,
        "comparisons": comparisons,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print("\n=== FuSE RSI A/B SUMMARY ===")
    print(json.dumps(out_report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
