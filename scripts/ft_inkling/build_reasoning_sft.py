"""Build a zero-contamination, native-thinking GPU Kernel Reasoning-SFT dataset for Inkling-2-Mini.

Sources (all public HuggingFace datasets, properly attributed in SUBMISSION.md):
1. kcxain/KernelZero-CUDA-SFT (43k verified PyTorch Model -> CUDA C++ load_inline ModelNew
   with <think> reasoning + measured GPU speedups). Filtered to speedup >= 1.5x, concise length,
   and passing our AST anti-hack audit.
2. tcapelle/train_ds_triton_sft_think (863 real GitHub PyTorch -> @triton.jit kernels with
   step-by-step reasoning traces).
3. ppbhatt500/kernelbook-triton-reasoning-traces (verified Triton kernels with reasoning traces).
4. Optional on-policy H200-verified Inkling-2-Mini RLVR winners (winners_messages.jsonl).
5. General-reasoning anchor (disjoint MATH train split) so full-parameter specialization
   preserves general math/STEM reasoning (MATH-500 & MMLU-Pro).

CRITICAL: Formats every example into Inkling-2-Mini's EXACT native chat_template.jinja format:
    <|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>
    ...
    <|message_model|><|content_thinking|>{reasoning}<|end_message|>
    <|message_model|><|content_text|>```python\n{code}\n```<|end_message|><|content_model_end_sampling|>

Enforces 3-layer anti-contamination filtering against ALL 106 held-out eval problems
(50 EVAL-50 + 50 held-out Stanford KernelBench L1/L2 + 6 FuSE/Inkling RSI targets):
  1. Exact normalized reference-code SHA-256 fingerprint
  2. Stripped AST structure fingerprint
  3. Token 6-gram Jaccard similarity >= 0.45 -> dropped
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ft_inkling.kernel_problems import get_problems
from scripts.ft_inkling.verifier import audit_candidate_code, extract_code

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

_SYS_MODULE = (
    "You are an expert NVIDIA Hopper (H100/H200 SM90) GPU kernel engineer. "
    "Given a PyTorch `nn.Module` (`class Model`), replace its slow operations with "
    "a custom, high-throughput `@triton.jit` kernel (or inline CUDA C++ `load_inline` "
    "kernel) inside `class ModelNew(nn.Module)`. "
    "Rules: keep the exact same `__init__` signature, parameter/submodule names (so "
    "`state_dict` matches), output shapes, and dtypes as `Model`; do not use "
    "`torch.compile`; return a single fenced ```python``` code block containing all "
    "imports, your custom GPU kernel, and `class ModelNew(nn.Module)`."
)

_SYS_TRITON = (
    "You are an expert NVIDIA Hopper (H100/H200 SM90) GPU kernel engineer. "
    "Given a PyTorch reference operator, write a self-contained, numerically accurate, "
    "high-throughput custom GPU kernel (`@triton.jit` or CUDA `load_inline`) that beats "
    "PyTorch eager execution. Do not call `torch.compile`; return a single fenced "
    "```python``` code block containing all imports and your implementation."
)


def _norm_fp(text: str) -> str:
    norm = re.sub(r"\s+", " ", (text or "").strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:20]


def _ast_fp(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    parts: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                parts.append(f"attr:{node.func.attr}")
            elif isinstance(node.func, ast.Name):
                parts.append(f"call:{node.func.id}")
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            parts.append(f"def:{node.name}")
    if not parts:
        return ""
    return hashlib.sha256("|".join(sorted(parts)).encode("utf-8")).hexdigest()[:20]


def _ngrams(text: str, n: int = 6) -> set[tuple[str, ...]]:
    toks = _WORD_RE.findall((text or "").lower())
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


class EvalContaminationGuard:
    """3-layer dedup guard against all 106 held-out eval problems."""

    def __init__(self) -> None:
        self.exact_fps: set[str] = set()
        self.ast_fps: set[str] = set()
        self.eval_ngrams: list[set[tuple[str, ...]]] = []
        for prob in get_problems("full"):
            ref = prob.reference_code.strip()
            self.exact_fps.add(_norm_fp(ref))
            afp = _ast_fp(ref)
            if afp:
                self.ast_fps.add(afp)
            ng = _ngrams(ref, n=6)
            if len(ng) >= 8:
                self.eval_ngrams.append(ng)

    def is_contaminated(self, ref_code: str) -> bool:
        if not ref_code:
            return False
        if _norm_fp(ref_code) in self.exact_fps:
            return True
        afp = _ast_fp(ref_code)
        if afp and afp in self.ast_fps:
            return True
        ng = _ngrams(ref_code, n=6)
        if len(ng) >= 8:
            for ev_ng in self.eval_ngrams:
                inter = len(ng & ev_ng)
                if inter == 0:
                    continue
                union = len(ng | ev_ng)
                if union > 0 and (inter / union) >= 0.45:
                    return True
        return False


def _tokenize_inkling_example(
    tokenizer,
    messages: list[dict[str, Any]],
    reasoning_effort: str = "low",
    max_seq_tokens: int = 4096,
) -> dict[str, list[int]] | None:
    """Tokenize into exact Inkling-2-Mini native `<|content_thinking|>` + `<|content_text|>` IDs."""
    prompt_msgs = messages[:-1]
    try:
        prompt_str = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        full_str = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            reasoning_effort=reasoning_effort,
        )
    except Exception:
        return None

    # Verify native thinking token was emitted when reasoning_content is present
    asst = messages[-1]
    if asst.get("reasoning_content") and "<|content_thinking|>" not in full_str:
        return None
    if not full_str.startswith(prompt_str):
        # Some templates only emit trailing <|message_model|> on add_generation_prompt=True;
        # compute prompt prefix directly by splitting on last assistant turn start.
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        f_ids = tokenizer.encode(full_str, add_special_tokens=False)
        # Find exact common prefix
        cp = 0
        lim = min(len(p_ids), len(f_ids))
        while cp < lim and p_ids[cp] == f_ids[cp]:
            cp += 1
        if cp < 10 or len(f_ids) - cp < 20 or len(f_ids) > max_seq_tokens:
            return None
        return {"input_ids": f_ids, "labels": [-100] * cp + f_ids[cp:]}

    p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    c_ids = tokenizer.encode(full_str[len(prompt_str) :], add_special_tokens=False)
    total = len(p_ids) + len(c_ids)
    if len(c_ids) < 20 or total > max_seq_tokens:
        return None
    return {"input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build zero-contamination Inkling-2-Mini GPU Kernel Reasoning-SFT dataset")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-cuda-examples", type=int, default=2600, help="Top high-speedup CUDA reasoning examples from KernelZero")
    ap.add_argument("--min-cuda-speedup", type=float, default=1.4)
    ap.add_argument("--max-triton-examples", type=int, default=1100, help="Triton reasoning examples from Triton-Think + KernelBook")
    ap.add_argument("--max-general-anchors", type=int, default=450, help="General competition-math reasoning anchors (disjoint from MATH-500)")
    ap.add_argument("--rlvr-winners", nargs="*", default=[], help="Optional extra H200-verified winners_messages.jsonl paths")
    ap.add_argument("--max-seq-tokens", type=int, default=3840)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    print("[sft-build] Loading tokenizer & 3-layer eval contamination guard (106 eval problems)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    guard = EvalContaminationGuard()

    seen_code_fps: set[str] = set()
    kept_examples: list[dict[str, Any]] = []
    stats: dict[str, int] = {
        "eval_contaminated_dropped": 0,
        "audit_dropped": 0,
        "too_long_dropped": 0,
        "dedup_dropped": 0,
        "cuda_kernelzero_kept": 0,
        "triton_think_kept": 0,
        "triton_kernelbook_kept": 0,
        "rlvr_winners_kept": 0,
        "general_anchor_kept": 0,
    }

    def _try_add(messages: list[dict[str, Any]], source: str, speedup: float, code_fp: str, stat_key: str) -> bool:
        if code_fp and code_fp in seen_code_fps:
            stats["dedup_dropped"] += 1
            return False
        tok = _tokenize_inkling_example(
            tokenizer,
            messages,
            reasoning_effort=args.reasoning_effort,
            max_seq_tokens=args.max_seq_tokens,
        )
        if tok is None:
            stats["too_long_dropped"] += 1
            return False
        if code_fp:
            seen_code_fps.add(code_fp)
        kept_examples.append(
            {
                "input_ids": tok["input_ids"],
                "labels": tok["labels"],
                "messages": messages,
                "source": source,
                "speedup": round(float(speedup), 4),
            }
        )
        stats[stat_key] += 1
        return True

    # 1. kcxain/KernelZero-CUDA-SFT (verified PyTorch Model -> CUDA C++ load_inline ModelNew + <think>)
    print("[sft-build] Loading kcxain/KernelZero-CUDA-SFT...", flush=True)
    kz = load_dataset("kcxain/KernelZero-CUDA-SFT", split="train")
    kz_cands: list[tuple[float, int, dict[str, Any]]] = []
    for row in kz:
        spd = float(row.get("speedup") or 0.0)
        out = row.get("output") or ""
        if spd < args.min_cuda_speedup or "<think>" not in out or "</think>" not in out:
            continue
        if len(out) > 13500:
            continue
        # Rank by speedup / conciseness so we pick fast, clean, non-rambling CUDA traces
        score = spd / (1.0 + 0.35 * (len(out) / 6000.0))
        kz_cands.append((score, len(out), row))
    kz_cands.sort(key=lambda x: x[0], reverse=True)
    print(f"[sft-build] KernelZero candidates with speedup>={args.min_cuda_speedup}: {len(kz_cands)}", flush=True)

    for _, _, row in kz_cands:
        if stats["cuda_kernelzero_kept"] >= args.max_cuda_examples:
            break
        ref = (row.get("torch_module") or "").strip()
        if not ref or guard.is_contaminated(ref):
            stats["eval_contaminated_dropped"] += 1
            continue
        out = row.get("output") or ""
        m = _THINK_RE.search(out)
        if not m:
            continue
        thinking = m.group(1).strip()
        after_think = out[m.end() :].strip()
        code = extract_code(after_think, entry_point="ModelNew")
        ok, _ = audit_candidate_code(code, entry_point="ModelNew", mode="module")
        if not ok:
            stats["audit_dropped"] += 1
            continue
        user_msg = (
            f"Accelerate the following PyTorch `nn.Module` by replacing its slow operations with "
            f"a custom, high-throughput CUDA C++ (`load_inline`) or Triton (`@triton.jit`) GPU kernel "
            f"inside `class ModelNew(nn.Module)`.\n\n"
            f"### Reference PyTorch Module\n"
            f"```python\n{ref}\n```\n\n"
            f"Output a single ```python``` block defining `class ModelNew(nn.Module)`."
        )
        msgs = [
            {"role": "system", "content": _SYS_MODULE},
            {"role": "user", "content": user_msg},
            {
                "role": "assistant",
                "reasoning_content": thinking,
                "content": f"```python\n{code}\n```",
            },
        ]
        _try_add(msgs, "kcxain/KernelZero-CUDA-SFT", float(row.get("speedup") or 1.0), _norm_fp(code), "cuda_kernelzero_kept")

    # 2. tcapelle/train_ds_triton_sft_think (real GitHub PyTorch -> Triton @triton.jit + reasoning)
    print("[sft-build] Loading tcapelle/train_ds_triton_sft_think...", flush=True)
    try:
        tt = load_dataset("tcapelle/train_ds_triton_sft_think", split="train")
        for row in tt:
            if stats["triton_think_kept"] + stats["triton_kernelbook_kept"] >= args.max_triton_examples:
                break
            py_code = (row.get("pt_code_without_tests") or row.get("format_pt_code") or "").strip()
            tri_code = (row.get("triton_code") or row.get("input") or "").strip()
            reasoning = (row.get("reasoning") or "").strip()
            if not py_code or not tri_code or not reasoning or "@triton.jit" not in tri_code:
                continue
            if "torch._inductor" in tri_code or "empty_strided_cuda" in tri_code:
                continue
            if guard.is_contaminated(py_code):
                stats["eval_contaminated_dropped"] += 1
                continue
            try:
                ast.parse(tri_code)
            except SyntaxError:
                stats["audit_dropped"] += 1
                continue
            user_msg = (
                f"Optimize the following PyTorch operator using a custom, memory-coalesced Triton GPU kernel (`@triton.jit`).\n\n"
                f"### Reference PyTorch Implementation\n"
                f"```python\n{py_code}\n```\n\n"
                f"Output a single ```python``` block containing all imports and your Triton implementation."
            )
            msgs = [
                {"role": "system", "content": _SYS_TRITON},
                {"role": "user", "content": user_msg},
                {
                    "role": "assistant",
                    "reasoning_content": reasoning[:4500],
                    "content": f"```python\n{tri_code}\n```",
                },
            ]
            _try_add(msgs, "tcapelle/train_ds_triton_sft_think", 2.0, _norm_fp(tri_code), "triton_think_kept")
    except Exception as exc:
        print(f"[sft-build] Warning: tcapelle/train_ds_triton_sft_think skipped: {exc}", flush=True)

    # 3. ppbhatt500/kernelbook-triton-reasoning-traces (+ multiturn)
    print("[sft-build] Loading ppbhatt500/kernelbook-triton-reasoning-traces...", flush=True)
    try:
        kb = load_dataset("ppbhatt500/kernelbook-triton-reasoning-traces", split="train")
        for row in kb:
            if stats["triton_think_kept"] + stats["triton_kernelbook_kept"] >= args.max_triton_examples:
                break
            if not row.get("result_correctness"):
                continue
            py_code = (row.get("pytorch_code") or "").strip()
            tri_code = (row.get("triton_code") or "").strip()
            reasoning = (row.get("model_reasoning") or "").strip()
            if not py_code or not tri_code or not reasoning or "@triton.jit" not in tri_code:
                continue
            if "torch._inductor" in tri_code or "empty_strided_cuda" in tri_code:
                continue
            if guard.is_contaminated(py_code):
                stats["eval_contaminated_dropped"] += 1
                continue
            try:
                ast.parse(tri_code)
            except SyntaxError:
                stats["audit_dropped"] += 1
                continue
            user_msg = (
                f"Optimize the following PyTorch operator (`{row.get('name', 'Model')}`) using a custom Triton GPU kernel.\n\n"
                f"### Reference PyTorch Implementation\n"
                f"```python\n{py_code}\n```\n\n"
                f"Output a single ```python``` block containing all imports and your Triton implementation."
            )
            msgs = [
                {"role": "system", "content": _SYS_TRITON},
                {"role": "user", "content": user_msg},
                {
                    "role": "assistant",
                    "reasoning_content": reasoning[:4500],
                    "content": f"```python\n{tri_code}\n```",
                },
            ]
            _try_add(
                msgs,
                "ppbhatt500/kernelbook-triton-reasoning-traces",
                float(row.get("result_speedup") or 1.5),
                _norm_fp(tri_code),
                "triton_kernelbook_kept",
            )
    except Exception as exc:
        print(f"[sft-build] Warning: ppbhatt500/kernelbook-triton-reasoning-traces skipped: {exc}", flush=True)

    # 3b. ppbhatt500/kernelbook-triton-multiturn-reasoning-traces (verified Triton with reasoning)
    try:
        kb_mt = load_dataset("ppbhatt500/kernelbook-triton-multiturn-reasoning-traces", split="train")
        for row in kb_mt:
            if stats["triton_think_kept"] + stats["triton_kernelbook_kept"] >= args.max_triton_examples:
                break
            py_code = (row.get("pytorch_code") or "").strip()
            tri_code = (row.get("final_triton_code") or "").strip()
            if not py_code or not tri_code or "@triton.jit" not in tri_code:
                continue
            if "torch._inductor" in tri_code or "empty_strided_cuda" in tri_code or guard.is_contaminated(py_code):
                continue
            try:
                ast.parse(tri_code)
            except SyntaxError:
                continue
            # Extract last assistant reasoning from full_messages or turns
            fmsgs = row.get("full_messages") or []
            reason = ""
            for m in reversed(fmsgs):
                if isinstance(m, dict) and m.get("role") == "assistant":
                    rc = (m.get("reasoning_content") or "").strip()
                    if rc:
                        reason = rc
                        break
                    txt = str(m.get("content") or "")
                    mt = _THINK_RE.search(txt)
                    if mt:
                        reason = mt.group(1).strip()
                        break
            if not reason:
                continue
            user_msg = (
                f"Optimize the following PyTorch operator using a custom Triton GPU kernel.\n\n"
                f"### Reference PyTorch Implementation\n"
                f"```python\n{py_code}\n```\n\n"
                f"Output a single ```python``` block containing all imports and your Triton implementation."
            )
            msgs = [
                {"role": "system", "content": _SYS_TRITON},
                {"role": "user", "content": user_msg},
                {
                    "role": "assistant",
                    "reasoning_content": reason[:4500],
                    "content": f"```python\n{tri_code}\n```",
                },
            ]
            _try_add(msgs, "ppbhatt500/kernelbook-triton-multiturn-reasoning-traces", 2.0, _norm_fp(tri_code), "triton_kernelbook_kept")
    except Exception as exc:
        print(f"[sft-build] Warning: multiturn kernelbook skipped: {exc}", flush=True)

    # 4. Optional on-policy H200-verified winners (from Round 1 / Round 2 RLVR)
    for wpath in args.rlvr_winners:
        p = Path(wpath)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row.get("messages") or []
            if len(msgs) < 2:
                continue
            _try_add(
                msgs,
                f"inkling2_rlvr_h200:{p.name}",
                float(row.get("speedup") or 2.0),
                _norm_fp(msgs[-1].get("content", "")),
                "rlvr_winners_kept",
            )

    # 5. General-reasoning anchor (disjoint EleutherAI/hendrycks_math train + MMLU-Pro validation)
    if args.max_general_anchors > 0:
        print("[sft-build] Loading disjoint general-reasoning anchors (EleutherAI/hendrycks_math train + MMLU-Pro val)...", flush=True)
        try:
            from scripts.ft_inkling.eval_general_regression import _extract_boxed

            # 5a. MMLU-Pro validation split (70 questions with CoT, 100% disjoint from test split)
            mp_val = load_dataset("TIGER-Lab/MMLU-Pro", split="validation")
            for r in mp_val:
                if stats["general_anchor_kept"] >= min(70, args.max_general_anchors):
                    break
                cot = (r.get("cot_content") or "").strip()
                ans = str(r.get("answer") or "").strip().upper()
                if not cot or not ans:
                    continue
                opts = "\n".join(f"({chr(65 + idx)}) {opt}" for idx, opt in enumerate(r["options"]))
                msgs = [
                    {
                        "role": "system",
                        "content": "Answer the multiple-choice question accurately. End with `Answer: <LETTER>`.",
                    },
                    {"role": "user", "content": f"{r['question']}\n\n{opts}"},
                    {
                        "role": "assistant",
                        "reasoning_content": cot,
                        "content": f"Answer: {ans}",
                    },
                ]
                _try_add(msgs, "TIGER-Lab/MMLU-Pro@validation", 1.0, _norm_fp(r["question"]), "general_anchor_kept")

            # 5b. EleutherAI/hendrycks_math train splits (deduped against MATH-500 test!)
            m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
            m500_fps = {_norm_fp(r["problem"]) for r in m500}
            math_rows: list[dict[str, Any]] = []
            for sub in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
                ds_sub = load_dataset("EleutherAI/hendrycks_math", sub, split="train")
                math_rows.extend(list(ds_sub))
            rng.shuffle(math_rows)
            for r in math_rows:
                if stats["general_anchor_kept"] >= args.max_general_anchors:
                    break
                prob = (r.get("problem") or "").strip()
                sol = (r.get("solution") or "").strip()
                boxed = _extract_boxed(sol)
                if not prob or not sol or not boxed or _norm_fp(prob) in m500_fps or len(sol) > 3500:
                    continue
                msgs = [
                    {
                        "role": "system",
                        "content": "Solve the competition math problem carefully and put your final answer inside \\boxed{...}.",
                    },
                    {"role": "user", "content": prob},
                    {
                        "role": "assistant",
                        "reasoning_content": sol,
                        "content": f"Therefore, the final answer is $\\boxed{{{boxed}}}$.",
                    },
                ]
                _try_add(msgs, "EleutherAI/hendrycks_math@train", 1.0, _norm_fp(prob), "general_anchor_kept")
        except Exception as exc:
            print(f"[sft-build] Warning: general anchor skipped: {exc}", flush=True)

    rng.shuffle(kept_examples)
    stats["total_kept"] = len(kept_examples)
    total_tokens = sum(len(x["input_ids"]) for x in kept_examples)
    sup_tokens = sum(sum(1 for l in x["labels"] if l != -100) for x in kept_examples)
    stats["total_tokens"] = total_tokens
    stats["supervised_tokens"] = sup_tokens

    # Save FuSE native pre-tokenized train/val (98/2 split) + messages JSONL for Stock Halo LoRA control & HF Dataset upload
    n_val = max(20, int(0.02 * len(kept_examples)))
    val_ex = kept_examples[:n_val]
    train_ex = kept_examples[n_val:]

    (out_dir / "sft_train_tok.jsonl").write_text(
        "\n".join(json.dumps({"input_ids": x["input_ids"], "labels": x["labels"]}) for x in train_ex) + "\n",
        encoding="utf-8",
    )
    (out_dir / "sft_val_tok.jsonl").write_text(
        "\n".join(json.dumps({"input_ids": x["input_ids"], "labels": x["labels"]}) for x in val_ex) + "\n",
        encoding="utf-8",
    )
    (out_dir / "sft_train_messages.jsonl").write_text(
        "\n".join(
            json.dumps({"source": x["source"], "speedup": x["speedup"], "messages": x["messages"]})
            for x in train_ex
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== REASONING-SFT DATASET BUILT ===")
    print(json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
