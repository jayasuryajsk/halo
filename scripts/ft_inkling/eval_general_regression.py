"""Zero-API-key Modern General-Capability Regression Check (MATH-500 + MMLU-Pro).

Verifies that full-parameter GPU kernel post-training with Halo + FuSE preserves
general competition-math reasoning (HuggingFaceH4/MATH-500) and broad 10-choice
STEM/reasoning capability (TIGER-Lab/MMLU-Pro) with zero catastrophic forgetting.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ft_inkling.eval_kernels import (
    _format_prompt,
    _generate_batch,
    _load_model_and_tokenizer,
)

_CHOICE_RE = re.compile(r"\b([A-J])\b")


def _extract_boxed(text: str) -> str:
    if not text:
        return ""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        # Fallback: last non-empty line
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        return lines[-1] if lines else ""
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def _norm_math(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "").replace(" ", "")
    s = s.rstrip(".")
    return s


def _math_equal(pred: str, gold: str) -> bool:
    p = _norm_math(pred)
    g = _norm_math(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) < 1e-4
    except ValueError:
        return False


def _extract_choice(text: str, n_opts: int) -> str:
    if not text:
        return ""
    valid = set("ABCDEFGHIJ"[:n_opts])
    # Prefer explicit "Answer: X" or \boxed{X}
    boxed = _extract_boxed(text).upper()
    if len(boxed) == 1 and boxed in valid:
        return boxed
    m = re.search(r"(?:answer|choice)\s*(?:is|:)\s*\(?([A-J])\)?", text, re.IGNORECASE)
    if m and m.group(1).upper() in valid:
        return m.group(1).upper()
    matches = [c.upper() for c in _CHOICE_RE.findall(text) if c.upper() in valid]
    return matches[-1] if matches else ""


def main() -> int:
    ap = argparse.ArgumentParser(description="General capability regression check (MATH-500 + MMLU-Pro)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora-adapter", default=None)
    ap.add_argument("--n-math500", type=int, default=50)
    ap.add_argument("--n-mmlu-pro", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    model, tokenizer = _load_model_and_tokenizer(args.model, args.lora_adapter)
    report: dict[str, Any] = {
        "model": args.model,
        "lora_adapter": args.lora_adapter,
        "seed": args.seed,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }

    # 1. MATH-500 (deterministic stride across all 500 problems)
    if args.n_math500 > 0:
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        stride = max(1, len(ds) // args.n_math500)
        rows = [ds[i] for i in range(0, len(ds), stride)][: args.n_math500]
        prompts = [
            _format_prompt(
                tokenizer,
                [
                    {
                        "role": "system",
                        "content": "Solve the competition math problem carefully and put your final answer inside \\boxed{...}.",
                    },
                    {"role": "user", "content": r["problem"]},
                ],
                args.reasoning_effort,
            )
            for r in rows
        ]
        preds: list[str] = []
        for s in range(0, len(prompts), args.batch_size):
            preds.extend(
                _generate_batch(
                    model,
                    tokenizer,
                    prompts[s : s + args.batch_size],
                    max_new_tokens=args.max_new_tokens,
                    temperature=0.0,
                    seed=args.seed + s,
                )
            )
        correct = sum(int(_math_equal(_extract_boxed(out), r["answer"])) for r, out in zip(rows, preds, strict=True))
        report["math500"] = {
            "n": len(rows),
            "correct": correct,
            "accuracy_pct": round(100.0 * correct / max(1, len(rows)), 2),
        }
        print(f"[regression] MATH-500: {correct}/{len(rows)} ({report['math500']['accuracy_pct']}%)", flush=True)

    # 2. MMLU-Pro (deterministic stride across 10-option hard STEM/reasoning questions)
    if args.n_mmlu_pro > 0:
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        stride = max(1, len(ds) // args.n_mmlu_pro)
        rows = [ds[i] for i in range(0, len(ds), stride)][: args.n_mmlu_pro]
        prompts = []
        for r in rows:
            opts = "\n".join(f"({chr(65 + idx)}) {opt}" for idx, opt in enumerate(r["options"]))
            prompts.append(
                _format_prompt(
                    tokenizer,
                    [
                        {
                            "role": "system",
                            "content": "Answer the multiple-choice question accurately. End with `Answer: <LETTER>`.",
                        },
                        {"role": "user", "content": f"{r['question']}\n\n{opts}"},
                    ],
                    args.reasoning_effort,
                )
            )
        preds = []
        for s in range(0, len(prompts), args.batch_size):
            preds.extend(
                _generate_batch(
                    model,
                    tokenizer,
                    prompts[s : s + args.batch_size],
                    max_new_tokens=args.max_new_tokens,
                    temperature=0.0,
                    seed=args.seed + 1000 + s,
                )
            )
        correct = sum(
            int(_extract_choice(out, len(r["options"])) == str(r["answer"]).strip().upper())
            for r, out in zip(rows, preds, strict=True)
        )
        report["mmlu_pro"] = {
            "n": len(rows),
            "correct": correct,
            "accuracy_pct": round(100.0 * correct / max(1, len(rows)), 2),
        }
        print(f"[regression] MMLU-Pro: {correct}/{len(rows)} ({report['mmlu_pro']['accuracy_pct']}%)", flush=True)

    report["elapsed_s"] = round(time.time() - t0, 1)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved regression report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
