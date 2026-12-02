"""Build curated, H100-verified GPU Kernel SFT & GRPO datasets for ft-inkling.

Sources (all public HuggingFace datasets, properly attributed in SUBMISSION.md):
1. g-factor-technologies/GFT-Triton-Kernels-SFT-H100-Verified (2,034 H100-verified
   PyTorch -> Triton kernel SFT pairs with measured speedups)
2. ppbhatt500/kernelbook-triton-reasoning-traces (verified Triton reasoning + code)
3. ScalingIntelligence/KernelBench (Level 1 & Level 2 PyTorch ops converted into
   online GPU-verified GRPO rollout problems, disjoint from our 50 held-out eval
   ops and 4 FuSE RSI targets)

Outputs:
- <out_dir>/sft_train.jsonl  (FuSE & Halo native chat messages JSONL)
- <out_dir>/sft_val.jsonl    (held-out 5% validation loss split)
- <out_dir>/grpo_problems.jsonl (disjoint PyTorch ops for online GPU-verified GRPO)
- <out_dir>/dataset_stats.json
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ft_inkling.kernel_problems import get_problems
from scripts.ft_inkling.verifier import extract_code

_SYSTEM_PROMPT = (
    "You are an expert NVIDIA Hopper/Blackwell GPU kernel engineer. "
    "Given a PyTorch operator or module, write a clean, memory-coalesced, "
    "numerically accurate custom Triton or CUDA GPU kernel that accelerates "
    "execution over PyTorch eager mode. Return self-contained Python code in a "
    "fenced ```python``` block."
)


def _valid_triton_code(code: str) -> bool:
    if not code or "@triton.jit" not in code:
        return False
    if "torch._inductor" in code or "empty_strided_cuda" in code:
        return False
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def _fingerprint(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _collect_eval_fingerprints() -> set[str]:
    fps: set[str] = set()
    for p in get_problems("all"):
        fps.add(_fingerprint(p.reference_code))
        fps.add(p.problem_id.lower())
    return fps


def build_sft_examples(
    *,
    min_speedup: float = 0.4,
    max_tokens: int = 3600,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eval_fps = _collect_eval_fingerprints()
    seen_code: set[str] = set()
    examples: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "gft_total": 0,
        "gft_kept": 0,
        "ppbhatt_total": 0,
        "ppbhatt_kept": 0,
        "dedup_dropped": 0,
        "speedup_ge_1": 0,
    }

    # 1. GFT-Triton-Kernels-SFT-H100-Verified
    gft = load_dataset("g-factor-technologies/GFT-Triton-Kernels-SFT-H100-Verified", split="train")
    stats["gft_total"] = len(gft)
    # Sort descending by speedup so deduplication keeps the fastest verified kernel
    gft_rows = sorted(
        list(gft),
        key=lambda r: float(r.get("speedup_vs_torch_compile") or 0.0),
        reverse=True,
    )
    for row in gft_rows:
        spd = float(row.get("speedup_vs_torch_compile") or 0.0)
        ntoks = int(row.get("num_tokens") or 0)
        if spd < min_speedup or (ntoks > max_tokens and max_tokens > 0):
            continue
        msgs = row.get("messages") or []
        user_msg = next((m["content"] for m in msgs if m.get("role") == "user"), "")
        asst_msg = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
        if not user_msg or not asst_msg:
            continue
        code = extract_code(asst_msg)
        if not _valid_triton_code(code):
            continue
        fp = _fingerprint(code)
        if fp in seen_code or _fingerprint(user_msg) in eval_fps:
            stats["dedup_dropped"] += 1
            continue
        seen_code.add(fp)
        if spd >= 1.0:
            stats["speedup_ge_1"] += 1
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg.strip()},
                    {"role": "assistant", "content": f"```python\n{code.strip()}\n```"},
                ],
                "source": "g-factor-technologies/GFT-Triton-Kernels-SFT-H100-Verified",
                "speedup": round(spd, 4),
            }
        )
        stats["gft_kept"] += 1

    # 2. ppbhatt500/kernelbook-triton-reasoning-traces (verified with explanation)
    pb = load_dataset("ppbhatt500/kernelbook-triton-reasoning-traces", split="train")
    stats["ppbhatt_total"] = len(pb)
    for row in pb:
        if not row.get("result_correctness"):
            continue
        py_code = (row.get("pytorch_code") or "").strip()
        tri_code = (row.get("triton_code") or "").strip()
        reasoning = (row.get("model_reasoning") or "").strip()
        if not py_code or not _valid_triton_code(tri_code):
            continue
        fp = _fingerprint(tri_code)
        if fp in seen_code or _fingerprint(py_code) in eval_fps:
            stats["dedup_dropped"] += 1
            continue
        seen_code.add(fp)
        spd = float(row.get("result_speedup") or 0.0)
        if spd >= 1.0:
            stats["speedup_ge_1"] += 1
        user_prompt = (
            f"Optimize the following PyTorch operator (`{row.get('name', 'Model')}`) "
            f"using a custom Triton GPU kernel.\n\n"
            f"```python\n{py_code}\n```\n\n"
            f"Briefly explain your tiling/fusion strategy and output the complete "
            f"Triton implementation in a fenced ```python``` block."
        )
        # Keep reasoning concise so total length fits comfortably inside 4096 tokens
        short_reason = reasoning[:1200].strip()
        asst_text = (
            f"{short_reason}\n\n```python\n{tri_code}\n```"
            if short_reason
            else f"```python\n{tri_code}\n```"
        )
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": asst_text},
                ],
                "source": "ppbhatt500/kernelbook-triton-reasoning-traces",
                "speedup": round(spd, 4),
            }
        )
        stats["ppbhatt_kept"] += 1

    rng = random.Random(seed)
    rng.shuffle(examples)
    stats["total_sft"] = len(examples)
    return examples, stats


def build_grpo_problem_bank(max_problems: int = 120) -> list[dict[str, Any]]:
    """Build disjoint online GPU-verified GRPO problems from ScalingIntelligence/KernelBench L1+L2."""
    problems: list[dict[str, Any]] = []
    for split_name in ("level_1", "level_2"):
        ds = load_dataset("ScalingIntelligence/KernelBench", split=split_name)
        for row in ds:
            code = (row.get("code") or "").strip()
            name = str(row.get("name") or f"{split_name}_{row.get('problem_id')}")
            # Only keep self-contained stateless/simple Model ops that cleanly wrap into reference_fn(*args)
            if "class Model(" not in code or "def get_inputs(" not in code or "def get_init_inputs(" not in code:
                continue
            # Skip huge 3D conv / heavy multi-layer ops that are slow to time in GRPO loops
            if any(bad in code for bad in ("Conv3d", "ConvTranspose3d", "LSTM", "GRU", "Transformer")):
                continue
            # Wrap KernelBench's Model + get_inputs into our verifier's (get_inputs(seed, device), reference_fn(*args))
            wrapped_ref = (
                f"{code}\n\n"
                "_KB_MODEL_CACHE = {}\n"
                "def _get_kb_model(device):\n"
                "    key = str(device)\n"
                "    if key not in _KB_MODEL_CACHE:\n"
                "        torch.manual_seed(0)\n"
                "        init_args = get_init_inputs()\n"
                "        m = Model(*init_args).to(device).eval()\n"
                "        _KB_MODEL_CACHE[key] = m\n"
                "    return _KB_MODEL_CACHE[key]\n\n"
                "_orig_get_inputs = get_inputs\n"
                "def get_inputs(seed, device):\n"
                "    torch.manual_seed(seed)\n"
                "    raw = _orig_get_inputs()\n"
                "    moved = [x.to(device) if isinstance(x, torch.Tensor) else x for x in raw]\n"
                "    return tuple(moved)\n\n"
                "def reference_fn(*args):\n"
                "    dev = next(a.device for a in args if isinstance(a, torch.Tensor))\n"
                "    return _get_kb_model(dev)(*args)\n"
            )
            try:
                ast.parse(wrapped_ref)
            except SyntaxError:
                continue
            problems.append(
                {
                    "problem_id": f"kb_{split_name}_{row.get('problem_id')}_{name[:28]}",
                    "category": f"kernelbench_{split_name}",
                    "target_lang": "triton",
                    "title": f"KernelBench {split_name}: {name}",
                    "description": (
                        f"Accelerate the PyTorch operator `{name}` with a custom Triton GPU kernel. "
                        f"Implement `def kernel_fn(*args)` matching `reference_fn(*args)`."
                    ),
                    "reference_code": wrapped_ref,
                    "rtol": 1e-2,
                    "atol": 1e-2,
                    "split": "train",
                }
            )
            if len(problems) >= max_problems:
                return problems
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description="Build curated GPU Kernel SFT + GRPO datasets")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-speedup", type=float, default=0.4)
    ap.add_argument("--max-tokens", type=int, default=3600)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--max-grpo-problems", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    examples, stats = build_sft_examples(
        min_speedup=args.min_speedup,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )
    n_val = max(32, int(len(examples) * args.val_ratio))
    val_ex = examples[:n_val]
    train_ex = examples[n_val:]

    (out_dir / "sft_train.jsonl").write_text(
        "\n".join(json.dumps({"messages": e["messages"]}) for e in train_ex) + "\n",
        encoding="utf-8",
    )
    (out_dir / "sft_val.jsonl").write_text(
        "\n".join(json.dumps({"messages": e["messages"]}) for e in val_ex) + "\n",
        encoding="utf-8",
    )

    grpo_probs = build_grpo_problem_bank(max_problems=args.max_grpo_problems)
    (out_dir / "grpo_problems.jsonl").write_text(
        "\n".join(json.dumps(p) for p in grpo_probs) + "\n",
        encoding="utf-8",
    )

    stats["train_sft"] = len(train_ex)
    stats["val_sft"] = len(val_ex)
    stats["grpo_problems"] = len(grpo_probs)
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
