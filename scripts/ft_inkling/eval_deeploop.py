"""Official reproducible evaluation script for Inkling-2-Mini-DeepLoop v2 (`ft-inkling`).

Evaluates any HuggingFace checkpoint (e.g. base `thinkingmachines/Inkling-2-Mini` or
`jayasuryajsk/inkling-2-mini-deeploop-v2`) across three strictly zero-contamination
zero-CoT (`reasoning_effort="none"`) benchmarks:

  1. OOD Procedural Multi-Pass Loop Scaling (`n=120` fresh seed-derived tasks:
     30 state_trace, 30 graph_path, 30 logic_sat, 30 mod_chain) across
     `loop_num_passes in (3, 4, 5, 6)`, greedy decoding.
  2. Unseen Real-World Zero-CoT Reasoning (`HuggingFaceH4/MATH-500` stratified 36 +
     `livebench/reasoning` 24 = 60 items, zero training overlap) at `loop_num_passes=3`,
     `reasoning_effort="none"`, low-temperature nucleus sampling (`T=0.2, top_p=0.95`).
  3. Held-Out Multi-Turn Agentic Tool Calling (`nvidia/Nemotron-SFT-Agentic-v4` first
     40 clean turns, strictly disjoint from training rows >= 500) at `loop_num_passes in (3, 6)`,
     `reasoning_effort="none"`, low-temperature nucleus sampling (`T=0.2, top_p=0.95`).

Usage (single seed — matches `finetune.eval_command` in `competition/submission.yaml`):
    python scripts/ft_inkling/eval_deeploop.py --model thinkingmachines/Inkling-2-Mini --seed 42
    python scripts/ft_inkling/eval_deeploop.py --model jayasuryajsk/inkling-2-mini-deeploop-v2 --seed 42

Multi-seed convenience mode (loads model once, runs all requested seeds):
    python scripts/ft_inkling/eval_deeploop.py --model jayasuryajsk/inkling-2-mini-deeploop-v2 --seeds 42,43,44 --out report.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ft_inkling.probe_latent_loop import (
    extract_answer,
    format_prompt,
    gen_graph_path,
    gen_logic_sat,
    gen_mod_chain,
    gen_state_trace,
    set_loop_passes,
)
from scripts.ft_inkling.probe_realworld_cot_gap import (
    check_real_answer,
    grade_tool_turn,
    load_agentic_eval_turns,
    load_real_reasoning,
    parse_inkling_tool_calls,
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _eos_ids(tokenizer, include_end_message: bool = False) -> list[int]:
    ids = [tokenizer.eos_token_id]
    names = ("<|content_model_end_sampling|>", "<|endoftext|>")
    if include_end_message:
        names = ("<|end_message|>",) + names
    for name in names:
        tid = tokenizer.convert_tokens_to_ids(name)
        if isinstance(tid, int) and tid >= 0 and tid not in ids:
            ids.append(tid)
    return ids


@torch.no_grad()
def _eval_ood_loop(
    model, tokenizer, items: list[dict[str, Any]], *, num_passes: int, batch_size: int = 30
) -> dict[str, Any]:
    set_loop_passes(model, num_passes)
    model.eval()
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id
    eos_ids = _eos_ids(tokenizer, include_end_message=True)

    t0 = time.time()
    ok_total = 0
    by_task: dict[str, list[int]] = {}
    tok_counts: list[int] = []

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prompts = [format_prompt(tokenizer, it["prompt"], "none") for it in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        plen = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=32,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_ids,
            use_cache=True,
        )
        for i, it in enumerate(batch):
            raw_ids = out[i, plen:].tolist()
            trimmed = []
            for tid in raw_ids:
                trimmed.append(tid)
                if tid in eos_ids:
                    break
            tok_counts.append(len(trimmed))
            txt = tokenizer.decode(trimmed, skip_special_tokens=False)
            pred = extract_answer(txt, it["answer_type"])
            ok = int(pred == it["answer"])
            ok_total += ok
            by_task.setdefault(it["task"], []).append(ok)

    elapsed = time.time() - t0
    acc = ok_total / max(len(items), 1)
    return {
        "passes": num_passes,
        "n": len(items),
        "acc": round(acc, 4),
        "task_acc": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_task.items())},
        "mean_toks": round(sum(tok_counts) / max(len(tok_counts), 1), 1),
        "sec_per_q": round(elapsed / max(len(items), 1), 3),
    }


@torch.no_grad()
def _eval_real_reasoning(
    model,
    tokenizer,
    items: list[dict[str, Any]],
    *,
    seed: int,
    num_passes: int = 3,
    temperature: float = 0.2,
    batch_size: int = 20,
) -> dict[str, Any]:
    _seed_everything(seed)
    set_loop_passes(model, num_passes)
    model.eval()
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id
    eos_ids = _eos_ids(tokenizer, include_end_message=False)

    t0 = time.time()
    m_ok, m_n, lb_ok, lb_n = 0, 0, 0, 0
    toks_list: list[int] = []

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": 160,
        "pad_token_id": pad_id,
        "eos_token_id": eos_ids,
        "use_cache": True,
    }
    if temperature > 0.0:
        gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
    else:
        gen_kwargs.update({"do_sample": False})

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prompts = [format_prompt(tokenizer, it["prompt"], "none") for it in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        plen = enc["input_ids"].shape[1]
        out = model.generate(**enc, **gen_kwargs)
        for i, it in enumerate(batch):
            raw_ids = out[i, plen:].tolist()
            trimmed = []
            for tid in raw_ids:
                trimmed.append(tid)
                if tid in eos_ids:
                    break
            toks_list.append(len(trimmed))
            txt = tokenizer.decode(trimmed, skip_special_tokens=False)
            ok = check_real_answer(txt, it["gold"], it["kind"])
            if it["kind"] == "math":
                m_ok += ok
                m_n += 1
            else:
                lb_ok += ok
                lb_n += 1

    elapsed = time.time() - t0
    tot_n = max(m_n + lb_n, 1)
    return {
        "passes": num_passes,
        "n": tot_n,
        "math500_acc": round(m_ok / max(m_n, 1), 4),
        "livebench_acc": round(lb_ok / max(lb_n, 1), 4),
        "overall_acc": round((m_ok + lb_ok) / tot_n, 4),
        "mean_toks": round(sum(toks_list) / tot_n, 1),
        "sec_per_q": round(elapsed / tot_n, 3),
    }


@torch.no_grad()
def _eval_tool_calling(
    model,
    tokenizer,
    turns: list[dict[str, Any]],
    *,
    seed: int,
    num_passes: int,
    temperature: float = 0.2,
    batch_size: int = 8,
) -> dict[str, Any]:
    _seed_everything(seed + 1000 * num_passes)
    set_loop_passes(model, num_passes)
    model.eval()
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id
    eos_ids = _eos_ids(tokenizer, include_end_message=False)

    t0 = time.time()
    totals = {"parsed": 0, "name_ok": 0, "keys_ok": 0, "exact_ok": 0}
    toks_list: list[int] = []

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": 160,
        "pad_token_id": pad_id,
        "eos_token_id": eos_ids,
        "use_cache": True,
    }
    if temperature > 0.0:
        gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
    else:
        gen_kwargs.update({"do_sample": False})

    for start in range(0, len(turns), batch_size):
        batch = turns[start : start + batch_size]
        prompts = []
        for tr in batch:
            try:
                p = tokenizer.apply_chat_template(
                    tr["history"],
                    tools=tr["tools"],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort="none",
                )
            except Exception:
                p = tokenizer.apply_chat_template(
                    tr["history"],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort="none",
                )
            if not p.endswith("<|message_model|>"):
                p = p + "<|message_model|>"
            prompts.append(p)
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        plen = enc["input_ids"].shape[1]
        out = model.generate(**enc, **gen_kwargs)
        for i, tr in enumerate(batch):
            raw_ids = out[i, plen:].tolist()
            trimmed = []
            for tid in raw_ids:
                trimmed.append(tid)
                if tid in eos_ids:
                    break
            toks_list.append(len(trimmed))
            txt = tokenizer.decode(trimmed, skip_special_tokens=False)
            pred = parse_inkling_tool_calls(txt)
            sc = grade_tool_turn(pred, tr["gold_calls"])
            for k in totals:
                totals[k] += sc[k]

    elapsed = time.time() - t0
    n = max(len(turns), 1)
    return {
        "passes": num_passes,
        "n": n,
        "parsed": round(totals["parsed"] / n, 4),
        "name_acc": round(totals["name_ok"] / n, 4),
        "keys_acc": round(totals["keys_ok"] / n, 4),
        "exact_acc": round(totals["exact_ok"] / n, 4),
        "mean_toks": round(sum(toks_list) / n, 1),
        "sec_per_turn": round(elapsed / n, 3),
    }


def eval_one_seed(
    model,
    tokenizer,
    real_items: list[dict[str, Any]],
    tool_turns: list[dict[str, Any]],
    *,
    seed: int,
    temperature: float,
    batch_size_ood: int,
    batch_size_real: int,
    batch_size_tool: int,
) -> dict[str, Any]:
    t0 = time.time()
    rng = random.Random(20261204 + seed)
    ood_items = (
        gen_state_trace(rng, 30)
        + gen_graph_path(rng, 30)
        + gen_logic_sat(rng, 30)
        + gen_mod_chain(rng, 30)
    )
    ood_by_p = {}
    for p in (3, 4, 5, 6):
        ood_by_p[f"p{p}"] = _eval_ood_loop(model, tokenizer, ood_items, num_passes=p, batch_size=batch_size_ood)
        print(
            f"  [seed={seed} OOD p={p}] acc={ood_by_p[f'p{p}']['acc']*100:5.1f}% "
            f"| toks={ood_by_p[f'p{p}']['mean_toks']:4.1f} | tasks={ood_by_p[f'p{p}']['task_acc']}",
            flush=True,
        )
    ood_p3_6_mean = sum(ood_by_p[f"p{p}"]["acc"] for p in (3, 4, 5, 6)) / 4.0

    real_p3 = _eval_real_reasoning(
        model, tokenizer, real_items, seed=seed, num_passes=3, temperature=temperature, batch_size=batch_size_real
    )
    print(
        f"  [seed={seed} REAL p=3] MATH-500={real_p3['math500_acc']*100:5.1f}% "
        f"| LiveBench={real_p3['livebench_acc']*100:5.1f}% | overall={real_p3['overall_acc']*100:5.1f}% "
        f"| toks={real_p3['mean_toks']:5.1f} | {real_p3['sec_per_q']:.2f}s/q",
        flush=True,
    )

    tool_p3 = _eval_tool_calling(
        model, tokenizer, tool_turns, seed=seed, num_passes=3, temperature=temperature, batch_size=batch_size_tool
    )
    tool_p6 = _eval_tool_calling(
        model, tokenizer, tool_turns, seed=seed, num_passes=6, temperature=temperature, batch_size=batch_size_tool
    )
    for label, tr in (("p=3", tool_p3), ("p=6", tool_p6)):
        print(
            f"  [seed={seed} TOOL {label}] parsed={tr['parsed']*100:5.1f}% | name={tr['name_acc']*100:5.1f}% "
            f"| keys={tr['keys_acc']*100:5.1f}% | exact={tr['exact_acc']*100:5.1f}% | toks={tr['mean_toks']:4.1f}",
            flush=True,
        )

    headline = 100.0 * (ood_p3_6_mean + real_p3["overall_acc"] + tool_p6["exact_acc"]) / 3.0
    res = {
        "seed": seed,
        "headline_score_pct": round(headline, 2),
        "ood_p3_6_mean_pct": round(ood_p3_6_mean * 100.0, 2),
        "real_reasoning_p3_pct": round(real_p3["overall_acc"] * 100.0, 2),
        "math500_p3_pct": round(real_p3["math500_acc"] * 100.0, 2),
        "livebench_p3_pct": round(real_p3["livebench_acc"] * 100.0, 2),
        "real_mean_toks": real_p3["mean_toks"],
        "tool_exact_p3_pct": round(tool_p3["exact_acc"] * 100.0, 2),
        "tool_exact_p6_pct": round(tool_p6["exact_acc"] * 100.0, 2),
        "ood_by_passes": ood_by_p,
        "real_p3": real_p3,
        "tool_p3": tool_p3,
        "tool_p6": tool_p6,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"EVAL_RESULT {json.dumps({'seed': seed, 'headline_score_pct': res['headline_score_pct'], 'ood_p3_6_mean_pct': res['ood_p3_6_mean_pct'], 'real_reasoning_p3_pct': res['real_reasoning_p3_pct'], 'tool_exact_p6_pct': res['tool_exact_p6_pct']})}",
        flush=True,
    )
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-contamination multi-seed eval for Inkling-2-Mini-DeepLoop v2")
    ap.add_argument("--model", required=True, help="HF model ID or local path")
    ap.add_argument("--revision", default=None, help="Optional HF revision")
    ap.add_argument("--seed", type=int, default=42, help="Single eval seed (overridden if --seeds is set)")
    ap.add_argument("--seeds", default="", help="Optional comma-separated seeds, e.g. 42,43,44")
    ap.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature for real/tool suites")
    ap.add_argument("--batch-size-ood", type=int, default=30)
    ap.add_argument("--batch-size-real", type=int, default=20)
    ap.add_argument("--batch-size-tool", type=int, default=8)
    ap.add_argument("--out", default="", help="Optional path to write full JSON report")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else [args.seed]
    print(f"[eval] Loading model={args.model} revision={args.revision} seeds={seeds}", flush=True)

    tok_kw = {"trust_remote_code": True}
    mod_kw: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": "cuda:0", "trust_remote_code": True}
    if args.revision:
        tok_kw["revision"] = args.revision
        mod_kw["revision"] = args.revision

    tokenizer = AutoTokenizer.from_pretrained(args.model, **tok_kw)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"
    model = AutoModelForImageTextToText.from_pretrained(args.model, **mod_kw)
    try:
        from halo.trainers.fuse.adapters.inkling2_loop import _install_grouped_mm_experts

        _install_grouped_mm_experts(torch.device("cuda:0"))
    except Exception:
        pass
    model.eval()

    real_items = load_real_reasoning(36, 24)
    tool_turns = load_agentic_eval_turns(40)

    per_seed = [
        eval_one_seed(
            model,
            tokenizer,
            real_items,
            tool_turns,
            seed=s,
            temperature=args.temperature,
            batch_size_ood=args.batch_size_ood,
            batch_size_real=args.batch_size_real,
            batch_size_tool=args.batch_size_tool,
        )
        for s in seeds
    ]

    def _mean(key: str) -> float:
        return round(sum(r[key] for r in per_seed) / len(per_seed), 2)

    summary = {
        "model": args.model,
        "revision": args.revision,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seeds": seeds,
        "temperature": args.temperature,
        "headline_score_pct": _mean("headline_score_pct"),
        "ood_p3_6_mean_pct": _mean("ood_p3_6_mean_pct"),
        "ood_p3_pct": round(sum(r["ood_by_passes"]["p3"]["acc"] for r in per_seed) / len(per_seed) * 100.0, 2),
        "ood_p4_pct": round(sum(r["ood_by_passes"]["p4"]["acc"] for r in per_seed) / len(per_seed) * 100.0, 2),
        "ood_p5_pct": round(sum(r["ood_by_passes"]["p5"]["acc"] for r in per_seed) / len(per_seed) * 100.0, 2),
        "ood_p6_pct": round(sum(r["ood_by_passes"]["p6"]["acc"] for r in per_seed) / len(per_seed) * 100.0, 2),
        "real_reasoning_p3_pct": _mean("real_reasoning_p3_pct"),
        "math500_p3_pct": _mean("math500_p3_pct"),
        "livebench_p3_pct": _mean("livebench_p3_pct"),
        "real_mean_toks": _mean("real_mean_toks"),
        "tool_exact_p3_pct": _mean("tool_exact_p3_pct"),
        "tool_exact_p6_pct": _mean("tool_exact_p6_pct"),
    }
    report = {"summary": summary, "per_seed": per_seed}
    print(f"\nEVAL_SUMMARY {json.dumps(summary)}", flush=True)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[eval] Saved report -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
