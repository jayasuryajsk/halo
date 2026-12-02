"""FuSE RSI Self-Improvement Harness (Gen 1 -> FuSE v1 -> Gen 2).

Benchmarks FuSE's real internal hot paths on GPU:
1. Adafactor factored second-moment EMA (vr/vc updates in optim/adafactor.py)
2. Adafactor normalized-square reduction (optim/triton_kernels.py)
3. Adafactor factored parameter update (optim/triton_kernels.py)
4. Blockwise 128x128 FP8 E4M3 -> BF16 dequantize (weights/fp8.py)

Can evaluate either baseline FuSE v0 implementations or model-generated
candidate kernels saved in a JSON report from ``eval_kernels.py --split fuse_rsi``,
and export winning verified kernels into ``halo/trainers/fuse/optim/rsi_kernels.py``
so Gen 2 training runs directly on Gen 1's own verified kernels.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ft_inkling.kernel_problems import FUSE_RSI_PROBLEMS
from scripts.ft_inkling.verifier import verify_candidate


def _bench_cuda(fn, args, warmup: int = 10, iters: int = 30) -> float:
    l2_buf = torch.empty(16 * 1024 * 1024, dtype=torch.int32, device=args[0].device)
    for _ in range(warmup):
        with torch.no_grad():
            fn(*(a.clone() if isinstance(a, torch.Tensor) else a for a in args))
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        cloned = tuple(a.clone() if isinstance(a, torch.Tensor) else a for a in args)
        l2_buf.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        with torch.no_grad():
            fn(*cloned)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


def benchmark_fuse_v0() -> dict[str, Any]:
    """Benchmark FuSE v0 baseline implementations on all 4 internal hot paths."""
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_fuse_v0 requires CUDA")
    device = torch.device("cuda:0")
    from halo.trainers.fuse.optim import triton_kernels as fuse_tk
    from halo.trainers.fuse.weights.fp8 import dequantize_blockwise

    results: dict[str, Any] = {}
    for prob in FUSE_RSI_PROBLEMS:
        ns: dict[str, Any] = {"torch": torch}
        exec(prob.reference_code, ns)
        args = ns["get_inputs"](42, device)
        eager_ms = _bench_cuda(ns["reference_fn"], args)

        # Also benchmark current FuSE v0 implementation where a custom Triton kernel already exists
        fuse_v0_ms = eager_ms
        if prob.problem_id == "fuse_rsi_02_adafactor_norm_sq" and fuse_tk.available():
            grad, vr, vc = args
            fuse_v0_ms = _bench_cuda(lambda g, r, c: fuse_tk.normalized_square_sum(g, r, c, 1e-8), (grad, vr, vc))
        elif prob.problem_id == "fuse_rsi_03_adafactor_apply_2d" and fuse_tk.available():
            param, grad, vr, vc, scale = args
            fuse_v0_ms = _bench_cuda(
                lambda p, g, r, c, sc: fuse_tk.apply_factored_update(
                    p, g, r, c, sc, 0.9999, 1.0, 1e-4, 1e-8, round_bf16=False, stochastic=False
                ),
                (param, grad, vr, vc, scale),
            )
        elif prob.problem_id == "fuse_rsi_04_fp8_blockwise_dequant":
            codes, scale = args
            fuse_v0_ms = _bench_cuda(lambda c, s: dequantize_blockwise(c, s, torch.bfloat16), (codes, scale))

        results[prob.problem_id] = {
            "title": prob.title,
            "eager_ms": round(eager_ms, 4),
            "fuse_v0_ms": round(fuse_v0_ms, 4),
        }
        print(
            f"[fuse_v0] {prob.problem_id:<36s} eager={eager_ms:.3f}ms  fuse_v0={fuse_v0_ms:.3f}ms",
            flush=True,
        )
    return results


def export_verified_rsi_kernels(report_path: Path, out_module: Path, min_speedup: float = 1.05) -> dict[str, Any]:
    """Extract verified winning model-written kernels from an eval_kernels report into a Python module."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    by_id = {p.problem_id: p for p in FUSE_RSI_PROBLEMS}

    accepted: dict[str, dict[str, Any]] = {}
    lines = [
        '"""Model-generated, execution-verified Triton kernels for FuSE v1 (RSI loop).',
        "",
        f"Auto-exported from {report_path.name} after passing AST anti-hack audit,",
        "3-seed numerical parity verification, and L2-flushed H100 timing.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "ACCEPTED_KERNELS: dict[str, dict[str, float]] = {}",
        "",
    ]

    for rec in report.get("records", []):
        pid = rec["problem_id"]
        best = rec.get("best", {})
        if pid not in by_id:
            continue
        if not (best.get("correct") and best.get("audit_ok") and best.get("speedup", 0.0) >= min_speedup):
            continue
        # Re-verify cleanly before accepting into FuSE v1
        recheck = verify_candidate(by_id[pid], f"```python\n{best['code']}\n```", benchmark=torch.cuda.is_available())
        if not (recheck.correct and recheck.audit_ok):
            continue
        if torch.cuda.is_available() and recheck.speedup < min_speedup:
            continue
        accepted[pid] = {
            "speedup_vs_eager": round(recheck.speedup, 4),
            "eager_ms": round(recheck.eager_ms, 4),
            "kernel_ms": round(recheck.kernel_ms, 4),
            "max_abs_err": recheck.max_abs_err,
        }
        # Namespace each accepted kernel cleanly to avoid symbol collisions
        lines.append(f"# --- {pid} ({recheck.speedup:.2f}x vs eager) ---")
        lines.append(f"_SRC_{pid.upper()} = {best['code']!r}")
        lines.append(f"ACCEPTED_KERNELS[{pid!r}] = {accepted[pid]!r}")
        lines.append("")

    out_module.parent.mkdir(parents=True, exist_ok=True)
    out_module.write_text("\n".join(lines), encoding="utf-8")
    summary = {
        "accepted_count": len(accepted),
        "total_targets": len(FUSE_RSI_PROBLEMS),
        "geomean_speedup_accepted": round(
            math.exp(sum(math.log(v["speedup_vs_eager"]) for v in accepted.values()) / len(accepted))
            if accepted
            else 1.0,
            4,
        ),
        "accepted": accepted,
        "exported_to": str(out_module),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="FuSE RSI self-improvement benchmark and kernel exporter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("bench-v0", help="Benchmark FuSE v0 baseline hot paths on CUDA")
    p_b.add_argument("--out", default=None)

    p_e = sub.add_parser("export", help="Verify and export winning model-written FuSE kernels")
    p_e.add_argument("--report", required=True, help="JSON output from eval_kernels.py --split fuse_rsi")
    p_e.add_argument("--out-module", default=str(ROOT / "halo/trainers/fuse/optim/rsi_kernels.py"))
    p_e.add_argument("--min-speedup", type=float, default=1.05)

    args = ap.parse_args()
    t0 = time.time()
    if args.cmd == "bench-v0":
        res = benchmark_fuse_v0()
        if args.out:
            Path(args.out).write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "targets": res}, indent=2))
    elif args.cmd == "export":
        export_verified_rsi_kernels(Path(args.report), Path(args.out_module), min_speedup=args.min_speedup)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
