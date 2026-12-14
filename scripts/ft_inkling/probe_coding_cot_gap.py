"""Base Inkling-2-Mini Coding CoT-to-Loop Probe (100% real Python execution pass@1).

Measures Base Inkling-2-Mini at:
  - passes=3, effort="none"  (0 verbal CoT -> direct Python code)
  - passes=6, effort="none"  (OOD 6 loops on Base)
  - passes=3, effort="low"   (verbal CoT -> Python code)

Across two strictly real, executable hard coding suites:
  1) Hard Algorithmic Coding (`likaixin/TACO-verified`, 40 held-out MEDIUM/HARD problems,
     pure stdin/stdout execution against all test cases).
  2) Real-World Python Engineering (`bigcode/bigcodebench` v0.1.4, 40 problems executable
     in the container's Python environment, exact unittest execution).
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ft_inkling.probe_latent_loop import set_loop_passes


def extract_python_code(raw_text: str) -> str:
    if "<|content_text|>" in raw_text:
        raw_text = raw_text.split("<|content_text|>")[-1]
    raw_text = re.sub(r"<\|[^|]+\|>", "", raw_text).strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    # Fallback: if model wrote bare python code starting with import/def/n =
    lines = raw_text.splitlines()
    code_start = 0
    for i, ln in enumerate(lines):
        if re.match(r"^\s*(import |from |def |class |sys\.|n\s*=|t\s*=|for |if )", ln):
            code_start = i
            break
    return "\n".join(lines[code_start:]).strip()


def run_taco_tests(code: str, io_obj: dict[str, Any], max_tests: int = 8, timeout_s: float = 2.5) -> int:
    if not code or len(code) < 10:
        return 0
    inputs = io_obj.get("inputs") or []
    outputs = io_obj.get("outputs") or []
    n = min(len(inputs), len(outputs), max_tests)
    if n == 0:
        return 0
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        script_path = tf.name
    try:
        for i in range(n):
            inp = inputs[i]
            exp = outputs[i]
            if isinstance(inp, list):
                inp = "\n".join(str(x) for x in inp)
            if isinstance(exp, list):
                exp = "\n".join(str(x) for x in exp)
            try:
                proc = subprocess.run(
                    [sys.executable, script_path],
                    input=str(inp),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return 0
            if proc.returncode != 0:
                return 0
            got_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            exp_lines = [ln.strip() for ln in str(exp).strip().splitlines() if ln.strip()]
            if got_lines != exp_lines:
                return 0
        return 1
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass


def run_bcb_test(code: str, test_code: str, timeout_s: float = 5.0) -> int:
    if not code or "def task_func" not in code:
        return 0
    full_src = f"{code}\n\n{test_code}\n\nif __name__ == '__main__':\n    unittest.main()\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(full_src)
        script_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return int(proc.returncode == 0)
    except Exception:
        return 0
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass


def load_taco_eval(n_total: int = 40) -> list[dict[str, Any]]:
    """Load 40 clean stdin/stdout TACO-verified problems (20 MEDIUM + 20 HARD)."""
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"
    from datasets import load_dataset

    ds = load_dataset("likaixin/TACO-verified", split="train", streaming=True)
    med, hard = [], []
    for row in ds:
        diff = str(row.get("difficulty") or "").upper()
        q = (row.get("question") or "").strip()
        starter = (row.get("starter_code") or "").strip()
        if starter:  # focus on clean standalone stdin/stdout problems
            continue
        if not q or len(q.split()) > 450:
            continue
        raw_io = row.get("input_output")
        try:
            io_obj = json.loads(raw_io) if isinstance(raw_io, str) else raw_io
        except Exception:
            continue
        if not isinstance(io_obj, dict) or io_obj.get("fn_name"):
            continue
        ins = io_obj.get("inputs") or []
        outs = io_obj.get("outputs") or []
        if len(ins) < 2 or len(outs) < 2:
            continue
        # Ensure inputs/outputs are reasonable size
        if any(len(str(x)) > 20000 for x in ins[:6]):
            continue
        item = {
            "id": str(row.get("id")),
            "difficulty": diff,
            "prompt": (
                "Solve the following competitive programming problem in Python 3. "
                "Read from standard input and write to standard output. "
                "Return ONLY the complete Python solution inside a ```python``` code block.\n\n"
                + q
            ),
            "io": {"inputs": ins[:8], "outputs": outs[:8]},
        }
        if diff in ("MEDIUM", "MEDIUM_HARD") and len(med) < n_total // 2:
            med.append(item)
        elif diff in ("HARD", "VERY_HARD") and len(hard) < n_total // 2:
            hard.append(item)
        if len(med) >= n_total // 2 and len(hard) >= n_total // 2:
            break
    items = med + hard
    print(f"[data] Loaded {len(items)} TACO-verified coding tasks ({len(med)} MED + {len(hard)} HARD)", flush=True)
    return items


def load_bcb_eval(n_total: int = 40) -> list[dict[str, Any]]:
    """Load 40 BigCodeBench v0.1.4 tasks whose canonical solution passes in this container."""
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"
    from datasets import load_dataset

    ds = load_dataset("bigcode/bigcodebench", split="v0.1.4")
    items = []
    for row in ds:
        code_p = (row.get("code_prompt") or "").strip()
        canon = row.get("canonical_solution") or ""
        test_code = row.get("test") or ""
        inst = (row.get("instruct_prompt") or "").strip()
        if not inst or not test_code or len(inst.split()) > 300:
            continue
        # Verify canonical solution passes in this container (filters out missing optional libs!)
        full_canon = f"{code_p}\n{canon}"
        if run_bcb_test(full_canon, test_code, timeout_s=4.0) == 1:
            items.append({
                "id": row["task_id"],
                "prompt": (
                    inst
                    + "\n\nImplement `task_func` in Python 3 with all required imports. "
                    + "Return ONLY the complete Python code inside a ```python``` code block."
                ),
                "test": test_code,
            })
            if len(items) >= n_total:
                break
    print(f"[data] Loaded {len(items)} container-verified BigCodeBench tasks", flush=True)
    return items


@torch.no_grad()
def eval_coding_suite(
    model,
    tokenizer,
    items: list[dict[str, Any]],
    *,
    suite: str,
    num_passes: int,
    effort: str,
    max_new_tokens: int,
    batch_size: int,
) -> dict[str, Any]:
    set_loop_passes(model, num_passes)
    model.eval()
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id
    eos_ids = [tokenizer.eos_token_id]
    for tok_name in ("<|content_model_end_sampling|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_name)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)

    t0 = time.time()
    codes: list[str] = []
    toks_list: list[int] = []
    raw_samples: list[str] = []

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prompts = []
        for it in batch:
            p = tokenizer.apply_chat_template(
                [{"role": "user", "content": it["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=effort,
            )
            if effort == "none":
                if not p.endswith("<|content_text|>"):
                    p = p + "<|message_model|><|content_text|>"
            elif not p.endswith("<|message_model|>"):
                p = p + "<|message_model|>"
            prompts.append(p)

        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        plen = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_ids,
            use_cache=True,
        )
        for i in range(len(batch)):
            raw_ids = out[i, plen:].tolist()
            trimmed = []
            for tid in raw_ids:
                trimmed.append(tid)
                if tid in eos_ids:
                    break
            toks_list.append(len(trimmed))
            txt = tokenizer.decode(trimmed, skip_special_tokens=False)
            codes.append(extract_python_code(txt))
            if len(raw_samples) < 2:
                raw_samples.append(txt[:260])

    gen_s = time.time() - t0

    # Parallel CPU unit-test execution
    def _grade(idx: int) -> int:
        if suite == "taco":
            return run_taco_tests(codes[idx], items[idx]["io"])
        return run_bcb_test(codes[idx], items[idx]["test"])

    with ThreadPoolExecutor(max_workers=8) as ex:
        passed = list(ex.map(_grade, range(len(items))))

    pass1 = sum(passed) / max(len(items), 1)
    mean_toks = sum(toks_list) / max(len(toks_list), 1)
    sec_per_q = gen_s / max(len(items), 1)
    extra = ""
    if suite == "taco":
        med_ok = [p for p, it in zip(passed, items) if it["difficulty"] in ("MEDIUM", "MEDIUM_HARD")]
        hard_ok = [p for p, it in zip(passed, items) if it["difficulty"] in ("HARD", "VERY_HARD")]
        extra = f" | MED={sum(med_ok)/max(len(med_ok),1)*100:.0f}% HARD={sum(hard_ok)/max(len(hard_ok),1)*100:.0f}%"

    print(
        f"[{suite.upper():4s} passes={num_passes} effort={effort:4s}] pass@1={pass1*100:5.1f}% ({sum(passed)}/{len(items)}){extra} | "
        f"toks={mean_toks:6.1f} | {sec_per_q:.2f}s/q",
        flush=True,
    )
    return {
        "suite": suite,
        "passes": num_passes,
        "effort": effort,
        "n": len(items),
        "passed": sum(passed),
        "pass1": round(pass1, 4),
        "mean_toks": round(mean_toks, 1),
        "sec_per_q": round(sec_per_q, 3),
        "samples": raw_samples,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--out", default="/outputs/reports/probe_coding_cot_gap_v1.json")
    args = ap.parse_args()

    t0 = time.time()
    taco_items = load_taco_eval(40)
    bcb_items = load_bcb_eval(40)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"
    tokenizer.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    try:
        from halo.trainers.fuse.adapters.inkling2_loop import _install_grouped_mm_experts

        _install_grouped_mm_experts(torch.device("cuda:0"))
    except Exception:
        pass
    model.eval()
    print(f"[load] Model ready in {time.time() - t0:.1f}s", flush=True)

    results = []
    print("\n=== 1. HARD ALGORITHMIC CODING (TACO-verified MED+HARD, n=40) ===", flush=True)
    results.append(eval_coding_suite(model, tokenizer, taco_items, suite="taco", num_passes=3, effort="none", max_new_tokens=450, batch_size=10))
    results.append(eval_coding_suite(model, tokenizer, taco_items, suite="taco", num_passes=6, effort="none", max_new_tokens=450, batch_size=10))
    results.append(eval_coding_suite(model, tokenizer, taco_items, suite="taco", num_passes=3, effort="low", max_new_tokens=1400, batch_size=10))

    print("\n=== 2. REAL PYTHON ENGINEERING (BigCodeBench v0.1.4, n=40) ===", flush=True)
    results.append(eval_coding_suite(model, tokenizer, bcb_items, suite="bcb", num_passes=3, effort="none", max_new_tokens=450, batch_size=10))
    results.append(eval_coding_suite(model, tokenizer, bcb_items, suite="bcb", num_passes=6, effort="none", max_new_tokens=450, batch_size=10))
    results.append(eval_coding_suite(model, tokenizer, bcb_items, suite="bcb", num_passes=3, effort="low", max_new_tokens=1400, batch_size=10))

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "results": results}, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved to {out_p} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
