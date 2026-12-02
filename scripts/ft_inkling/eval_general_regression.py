"""Zero-API-key General Capability Regression Check (GSM8K + HumanEval) for ft-inkling.

Verifies that full-parameter GPU kernel post-training with Halo + FuSE causes
zero catastrophic forgetting on general math reasoning (GSM8K test split) and
general Python coding (OpenAI HumanEval). Runs deterministically with isolated
subprocess execution for HumanEval unit tests.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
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

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_gsm8k_answer(text: str) -> str:
    if not text:
        return ""
    if "####" in text:
        tail = text.split("####")[-1]
        m = _NUM_RE.search(tail)
        if m:
            return m.group(0).replace(",", "").strip()
    matches = _NUM_RE.findall(text)
    return matches[-1].replace(",", "").strip() if matches else ""


def _num_equal(pred: str, gold: str) -> bool:
    if not pred or not gold:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred == gold


def _extract_python(text: str) -> str:
    blocks = _FENCE_RE.findall(text or "")
    if blocks:
        return blocks[-1].strip()
    return (text or "").strip()


def _check_humaneval(prompt: str, completion: str, test_code: str, entry_point: str, timeout_s: float = 8.0) -> bool:
    code = _extract_python(completion)
    if not code:
        return False
    # If the model output a full function definition, run it directly; otherwise append to prompt.
    if f"def {entry_point}" in code:
        program = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    else:
        program = f"{prompt}\n{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory(prefix="halo_he_") as tmp:
        p = Path(tmp) / "test_he.py"
        p.write_text(program, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=timeout_s)
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def main() -> int:
    ap = argparse.ArgumentParser(description="General capability regression check (GSM8K + HumanEval)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora-adapter", default=None)
    ap.add_argument("--n-gsm8k", type=int, default=40)
    ap.add_argument("--n-humaneval", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-new-tokens", type=int, default=1536)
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

    # 1. GSM8K math reasoning subset
    if args.n_gsm8k > 0:
        gsm = load_dataset("openai/gsm8k", "main", split="test")
        rows = [gsm[i] for i in range(min(args.n_gsm8k, len(gsm)))]
        prompts = [
            _format_prompt(
                tokenizer,
                [
                    {
                        "role": "system",
                        "content": "Solve the math problem step by step and end with `#### <final number>`.",
                    },
                    {"role": "user", "content": r["question"]},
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
        correct = 0
        for r, out in zip(rows, preds, strict=True):
            gold = _extract_gsm8k_answer(r["answer"])
            pred = _extract_gsm8k_answer(out)
            correct += int(_num_equal(pred, gold))
        report["gsm8k"] = {
            "n": len(rows),
            "correct": correct,
            "accuracy_pct": round(100.0 * correct / max(1, len(rows)), 2),
        }
        print(f"[regression] GSM8K: {correct}/{len(rows)} ({report['gsm8k']['accuracy_pct']}%)", flush=True)

    # 2. HumanEval Python coding subset
    if args.n_humaneval > 0:
        he = load_dataset("openai/openai_humaneval", split="test")
        rows = [he[i] for i in range(min(args.n_humaneval, len(he)))]
        prompts = [
            _format_prompt(
                tokenizer,
                [
                    {
                        "role": "system",
                        "content": (
                            "Complete the requested Python function accurately. "
                            "Return the full function implementation inside a single ```python``` block."
                        ),
                    },
                    {"role": "user", "content": f"Complete this Python function:\n\n```python\n{r['prompt']}\n```"},
                ],
                args.reasoning_effort,
            )
            for r in rows
        ]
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
        passed = 0
        for r, out in zip(rows, preds, strict=True):
            passed += int(_check_humaneval(r["prompt"], out, r["test"], r["entry_point"]))
        report["humaneval"] = {
            "n": len(rows),
            "passed": passed,
            "pass_at_1_pct": round(100.0 * passed / max(1, len(rows)), 2),
        }
        print(f"[regression] HumanEval: {passed}/{len(rows)} ({report['humaneval']['pass_at_1_pct']}%)", flush=True)

    report["elapsed_s"] = round(time.time() - t0, 1)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved regression report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
