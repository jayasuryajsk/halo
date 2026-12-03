"""Deep CUDA kernel + phase profiler for FuSE v1 on 1x H200 (26.39B Inkling-2-Mini).

Measures exact phase timings (forward, head, replay, update_wait, update_stats,
update_apply, io_update), engine diagnostics (resident layers, capture device,
Halo Triton patch activation), and torch.profiler top CUDA kernels.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from halo.trainers.fuse.config import from_dict
from halo.trainers.fuse.train.trainer import build_session


def _make_synth_jsonl(path: Path, n_rows: int = 32, seq_len: int = 2048) -> None:
    rows = []
    for i in range(n_rows):
        ids = [((i * 131 + j * 17) % 30000) + 100 for j in range(seq_len)]
        labels = [-100] * 64 + ids[64:]
        rows.append(json.dumps({"input_ids": ids, "labels": labels}))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _categorize_kernel(name: str) -> str:
    n = name.lower()
    if "grouped" in n or "cutlass" in n and "moe" in n:
        return "MoE_grouped_mm"
    if "flash" in n or "inkling" in n and "attn" in n or "sdpa" in n:
        return "Attention"
    if "softcap" in n or "swiglu" in n or "silu" in n:
        return "SwiGLU_Softcap"
    if "rmsnorm" in n or "layer_norm" in n or "block_attn_res" in n or "message_attn" in n:
        return "Norm_BlockRes"
    if "conv" in n or "short_conv" in n:
        return "ShortConv"
    if "adafactor" in n or "_rsi_" in n or "stochastic" in n or "norm_sq" in n:
        return "Adafactor_Opt"
    if "gemm" in n or "gemv" in n or "cublas" in n or "cutlass" in n or "nvjet" in n or "matmul" in n:
        return "GEMM_Linear"
    if "memcpy" in n or "memset" in n:
        return "Memcpy_Memset"
    if "gather" in n or "scatter" in n or "index" in n or "sort" in n or "radix" in n or "bincount" in n:
        return "Index_Sort_MoERoute"
    if "softmax" in n or "nll" in n or "cross_entropy" in n or "log_softmax" in n:
        return "Head_Softmax_CE"
    return "Elementwise_Other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--chunk-tokens", type=int, default=8192)
    ap.add_argument("--chunks-per-step", type=int, default=1)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--extra-chunks", default="", help="Comma-separated extra chunks_per_step to bench on same engine, e.g. 2,4")
    ap.add_argument("--capture", default="auto")
    ap.add_argument("--compile-layers", action="store_true")
    ap.add_argument("--out", default="/outputs/reports/fuse_profile_h200.json")
    args = ap.parse_args()

    os.environ.setdefault("FUSE_RSI_KERNELS", "1")

    with tempfile.TemporaryDirectory(prefix="fuse_prof_") as tmp:
        tmp_path = Path(tmp)
        data_path = tmp_path / "synth.jsonl"
        _make_synth_jsonl(data_path, n_rows=64, seq_len=2048)

        cfg = from_dict(
            {
                "model": {
                    "path": args.model,
                    "dtype": "bfloat16",
                    "device_map": "cuda:0",
                    "attn_implementation": "eager",
                    "trust_remote_code": True,
                },
                "data": {
                    "train": str(data_path),
                    "max_length": args.chunk_tokens,
                    "chunk_tokens": args.chunk_tokens,
                    "buckets": [args.chunk_tokens],
                    "pack": True,
                },
                "train": {
                    "output_dir": str(tmp_path / "out"),
                    "mode": "sft",
                    "steps": args.steps,
                    "chunks_per_step": args.chunks_per_step,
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
                    "seed": 42,
                    "export_at_end": False,
                },
                "engine": {
                    "devices": "auto",
                    "overlap": True,
                    "capture": args.capture,
                    "head_chunk_tokens": 2048,
                    "compute_dtype": "bfloat16",
                    "use_triton": True,
                    "resident_layers": "auto",
                    "fast_kernels": True,
                    "compile_layers": args.compile_layers,
                },
            }
        )

        session = build_session(cfg)
        engine = session.engine
        adapter = engine.adapter

        diag = {
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_total_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
            "adapter": type(adapter).__name__,
            "halo_triton_enabled": getattr(adapter, "_halo_triton_enabled", None),
            "flash_enabled": getattr(adapter, "_flash_enabled", None),
            "grouped_mm": engine.grouped_mm,
            "capture": engine.capture,
            "resident_layers_count": len(engine.resident_modules),
            "total_physical_layers": len(engine.store),
            "schedule_steps": len(engine.schedule),
            "stream_steps_count": len(engine._stream_steps),
            "loop_grads_on_cuda": engine.loop_grads_on_cuda,
            "compile_layers": args.compile_layers,
            "io_masters": {k: (list(v.shape), str(v.dtype), str(v.device)) for k, v in engine.io_masters.items()},
            "fuse_rsi_kernels": os.environ.get("FUSE_RSI_KERNELS"),
        }
        print(f"[DIAG] {json.dumps(diag, indent=2)}", flush=True)

        records = []
        n_chunks = args.chunks_per_step
        for s in range(args.steps):
            chunks = session.batcher.take(n_chunks)
            rec = engine.step(chunks)
            records.append(rec)
            print(
                f"[STEP {s+1}/{args.steps}] s={rec['seconds']:.3f} "
                f"in_tok/s={rec['input_tokens']/rec['seconds']:.1f} "
                f"sup_tok/s={rec['tok_per_s']:.1f} "
                f"loss={rec['loss']:.5f} "
                f"peak_gib={rec['memory']['gpu_peak_reserved_gib'][0]:.2f} "
                f"retain={getattr(engine, '_last_retain_steps', 0)} "
                f"phases={json.dumps(rec['phases'])}",
                flush=True,
            )

        # Profile one steady step
        chunks = session.batcher.take(n_chunks)
        torch.cuda.synchronize()
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
            profile_memory=False,
        ) as prof:
            prof_rec = engine.step(chunks)
            torch.cuda.synchronize()

        key_avgs = prof.key_averages()
        cuda_events = sorted(
            [e for e in key_avgs if getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) > 0],
            key=lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)),
            reverse=True,
        )

        total_cuda_us = sum(
            getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) for e in cuda_events
        )
        cat_us: dict[str, float] = defaultdict(float)
        top_cuda = []
        for e in cuda_events:
            us = getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
            cat = _categorize_kernel(e.key)
            cat_us[cat] += us
            if len(top_cuda) < 40:
                top_cuda.append(
                    {
                        "name": e.key[:120],
                        "category": cat,
                        "count": e.count,
                        "self_cuda_ms": round(us / 1000.0, 2),
                        "pct": round(100.0 * us / max(1.0, total_cuda_us), 2),
                    }
                )

        cat_summary = sorted(
            [
                {"category": k, "cuda_ms": round(v / 1000.0, 2), "pct": round(100.0 * v / max(1.0, total_cuda_us), 2)}
                for k, v in cat_us.items()
            ],
            key=lambda x: x["cuda_ms"],
            reverse=True,
        )

        print("\n=== CATEGORY BREAKDOWN (CUDA self time) ===", flush=True)
        print(f"Total GPU kernel time: {total_cuda_us / 1000.0:.1f} ms (wall step: {prof_rec['seconds']*1000:.1f} ms)", flush=True)
        for row in cat_summary:
            print(f"  {row['category']:22s}: {row['cuda_ms']:8.2f} ms ({row['pct']:5.2f}%)", flush=True)

        print("\n=== TOP 30 CUDA KERNELS ===", flush=True)
        for i, k in enumerate(top_cuda[:30], 1):
            print(f"  {i:2d}. [{k['category']:18s}] {k['self_cuda_ms']:7.2f} ms ({k['pct']:5.2f}%, n={k['count']:5d}) {k['name']}", flush=True)

        extra_results = {}
        if args.extra_chunks:
            for cs_str in args.extra_chunks.split(","):
                cs_str = cs_str.strip()
                if not cs_str:
                    continue
                cs = int(cs_str)
                print(f"\n=== BENCH chunks_per_step={cs} ({cs * args.chunk_tokens} tok/step) ===", flush=True)
                cs_recs = []
                for s in range(3):
                    ch = session.batcher.take(cs)
                    r = engine.step(ch)
                    cs_recs.append(r)
                    print(
                        f"[CS={cs} STEP {s+1}/3] s={r['seconds']:.3f} "
                        f"in_tok/s={r['input_tokens']/r['seconds']:.1f} "
                        f"sup_tok/s={r['tok_per_s']:.1f} "
                        f"loss={r['loss']:.5f} "
                        f"peak_gib={r['memory']['gpu_peak_reserved_gib'][0]:.2f} "
                        f"retain={getattr(engine, '_last_retain_steps', 0)} "
                        f"phases={json.dumps(r['phases'])}",
                        flush=True,
                    )
                extra_results[str(cs)] = cs_recs

        report = {
            "diag": diag,
            "steps": records,
            "extra_chunks": extra_results,
            "profiled_step": prof_rec,
            "total_cuda_ms": round(total_cuda_us / 1000.0, 2),
            "categories": cat_summary,
            "top_cuda_kernels": top_cuda,
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved profile -> {out_path}", flush=True)
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
