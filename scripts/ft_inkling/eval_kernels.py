"""Deterministic, zero-API-key GPU Kernel Benchmark evaluator for ft-inkling.

Evaluates a base, LoRA, or FuSE full-parameter Inkling-2-Mini checkpoint on
the 50 held-out GPU kernel tasks (or the 4 FuSE RSI targets) using isolated
subprocess execution, kernelbench.com-style anti-hack AST audits, 3-seed
numerical parity verification, and L2-flushed CUDA-event H100 timing.

Example:
    python scripts/ft_inkling/eval_kernels.py \
        --model thinkingmachines/Inkling-2-Mini \
        --split eval --seed 42 --out eval_base_s42.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ft_inkling.kernel_problems import get_problems
from scripts.ft_inkling.verifier import VerifyResult, build_prompt, verify_candidate


def _load_model_and_tokenizer(model_path: str, lora_adapter: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"
    tokenizer.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0" if torch.cuda.is_available() else "cpu",
        trust_remote_code=True,
    )
    if lora_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, lora_adapter)
        model = model.merge_and_unload()

    model.eval()
    if torch.cuda.is_available():
        try:
            from halo.trainers.fuse.adapters.inkling2_loop import _install_grouped_mm_experts

            if _install_grouped_mm_experts(torch.device("cuda:0")):
                print("[eval] Enabled fused grouped_mm MoE experts for fast generation", flush=True)
        except Exception as exc:
            print(f"[eval] grouped_mm MoE patch skipped: {exc}", flush=True)
    return model, tokenizer


def _format_prompt(tokenizer, messages: list[dict[str, str]], reasoning_effort: str) -> str:
    if reasoning_effort:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=reasoning_effort,
            )
        except Exception:
            pass
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


@torch.no_grad()
def _generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    *,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = 42,
) -> list[str]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    prompt_len = enc["input_ids"].shape[1]
    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    out_ids = model.generate(**enc, **gen_kwargs)
    return [
        tokenizer.decode(out_ids[i, prompt_len:], skip_special_tokens=True)
        for i in range(len(prompts))
    ]


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}
    n_extracted = sum(1 for r in records if r["best"]["extracted"])
    n_audit = sum(1 for r in records if r["best"]["audit_ok"])
    n_compiled = sum(1 for r in records if r["best"]["compiled"])
    n_correct = sum(1 for r in records if r["best"]["correct"])
    n_fast1 = sum(1 for r in records if r["best"]["fast_1"])

    correct_speedups = [
        r["best"]["speedup"]
        for r in records
        if r["best"]["correct"] and r["best"]["speedup"] > 0
    ]
    geomean_correct = (
        math.exp(sum(math.log(s) for s in correct_speedups) / len(correct_speedups))
        if correct_speedups
        else 0.0
    )
    # Effective speedup over all N problems (failed/slower-than-1x clipped to 1.0 baseline)
    eff_speedups = [
        max(1.0, r["best"]["speedup"]) if r["best"]["correct"] else 1.0
        for r in records
    ]
    geomean_effective = math.exp(sum(math.log(s) for s in eff_speedups) / n)
    mean_reward = sum(r["best"]["reward"] for r in records) / n

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)

    cat_summary = {}
    for cat, items in sorted(by_cat.items()):
        cn = len(items)
        cs = [it["best"]["speedup"] for it in items if it["best"]["correct"] and it["best"]["speedup"] > 0]
        cat_summary[cat] = {
            "n": cn,
            "compiled_pct": round(100.0 * sum(1 for it in items if it["best"]["compiled"]) / cn, 2),
            "correct_pct": round(100.0 * sum(1 for it in items if it["best"]["correct"]) / cn, 2),
            "fast_1_pct": round(100.0 * sum(1 for it in items if it["best"]["fast_1"]) / cn, 2),
            "geomean_speedup_correct": round(
                math.exp(sum(math.log(s) for s in cs) / len(cs)) if cs else 0.0, 4
            ),
        }

    return {
        "num_problems": n,
        "extracted_pct": round(100.0 * n_extracted / n, 2),
        "audit_pass_pct": round(100.0 * n_audit / n, 2),
        "compile_pct": round(100.0 * n_compiled / n, 2),
        "correct_pct": round(100.0 * n_correct / n, 2),
        "fast_1_pct": round(100.0 * n_fast1 / n, 2),
        "geomean_speedup_correct": round(geomean_correct, 4),
        "geomean_speedup_effective": round(geomean_effective, 4),
        "mean_reward": round(mean_reward, 4),
        "by_category": cat_summary,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-API-key GPU kernel evaluator for ft-inkling")
    ap.add_argument("--model", required=True, help="HF repo id or local checkpoint path")
    ap.add_argument("--lora-adapter", default=None, help="Optional PEFT LoRA adapter path")
    ap.add_argument(
        "--split",
        default="full",
        choices=("eval", "fuse_rsi", "all", "kb_eval", "full"),
        help="Benchmark split: eval (50 ops), kb_eval (50 held-out KernelBench L1+L2), fuse_rsi (6 RSI targets), all, or full (106 ops)",
    )
    ap.add_argument("--limit", type=int, default=0, help="Evaluate only first N problems (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-samples", type=int, default=1, help="Samples per problem (pass@k)")
    ap.add_argument("--batch-size", type=int, default=54, help="Generation batch size")
    ap.add_argument("--reasoning-effort", default="low", help="Inkling-2 reasoning_effort (low/medium/high or empty)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=3072)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--from-completions", default=None, help="Skip generation and verify saved completions JSON")
    ap.add_argument("--out", required=True, help="Output JSON report path")
    args = ap.parse_args()

    problems = get_problems(args.split)
    if args.limit > 0:
        problems = problems[: args.limit]

    t0 = time.time()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comp_cache_path = out_path.with_suffix(".completions.json")

    if args.from_completions:
        all_completions = json.loads(Path(args.from_completions).read_text(encoding="utf-8"))
        print(f"[eval] Loaded {len(all_completions)} saved completions from {args.from_completions}", flush=True)
    else:
        print(f"[eval] Loading model={args.model} lora={args.lora_adapter} split={args.split} ({len(problems)} ops)")
        model, tokenizer = _load_model_and_tokenizer(args.model, args.lora_adapter)
        print(f"[eval] Model loaded in {time.time() - t0:.1f}s on {model.device}")

        # Phase 1: Batched generation across all problems x num_samples
        t_gen0 = time.time()
        all_completions = [[] for _ in problems]
        prompts = [_format_prompt(tokenizer, build_prompt(p), args.reasoning_effort) for p in problems]
        for s_idx in range(args.num_samples):
            for start in range(0, len(problems), args.batch_size):
                batch_prompts = prompts[start : start + args.batch_size]
                batch_out = _generate_batch(
                    model,
                    tokenizer,
                    batch_prompts,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    seed=args.seed + s_idx * 1009 + start,
                )
                for j, txt in enumerate(batch_out):
                    all_completions[start + j].append(txt)
                done_n = min(start + args.batch_size, len(problems))
                print(
                    f"[gen] sample {s_idx + 1}/{args.num_samples}: {done_n}/{len(problems)} "
                    f"({time.time() - t_gen0:.1f}s)",
                    flush=True,
                )

        comp_cache_path.write_text(json.dumps(all_completions), encoding="utf-8")
        print(f"[eval] Saved completions cache to {comp_cache_path}", flush=True)

        # Free GPU memory before running isolated CUDA verification/benchmark subprocesses!
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Phase 2: Isolated GPU verification & L2-flushed benchmarking
    records: list[dict[str, Any]] = []
    for idx, (prob, completions) in enumerate(zip(problems, all_completions, strict=True), 1):
        p_t0 = time.time()
        attempts: list[VerifyResult] = []
        for comp in completions:
            vr = verify_candidate(
                prob,
                comp,
                timeout_s=args.timeout,
                benchmark=True,
                warmup=args.warmup,
                iters=args.iters,
            )
            attempts.append(vr)

        # Pick highest-reward (then highest-speedup) attempt as best
        best = max(attempts, key=lambda r: (r.reward, r.speedup))
        rec = {
            "problem_id": prob.problem_id,
            "category": prob.category,
            "target_lang": prob.target_lang,
            "elapsed_s": round(time.time() - p_t0, 2),
            "best": best.to_dict(),
            "attempts": [a.to_dict() for a in attempts],
        }
        records.append(rec)
        status = (
            f"FAST({best.speedup:.2f}x)"
            if best.fast_1
            else (
                f"CORRECT({best.speedup:.2f}x)"
                if best.correct
                else ("COMPILED" if best.compiled else f"FAIL:{best.error[:60]}")
            )
        )
        print(
            f"[{idx:02d}/{len(problems):02d}] {prob.problem_id:<34s} {status:<30s} "
            f"r={best.reward:.3f} ({rec['elapsed_s']:.1f}s)",
            flush=True,
        )

    summary = summarize_results(records)
    report = {
        "model": args.model,
        "lora_adapter": args.lora_adapter,
        "split": args.split,
        "seed": args.seed,
        "num_samples": args.num_samples,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_s": round(time.time() - t0, 1),
        "summary": summary,
        "records": records,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
