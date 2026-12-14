"""5-minute Base Inkling-2-Mini baseline probe on real-world CoT-to-Loop headroom:

1. Multi-turn Agentic Tool-Calling (`nvidia/Nemotron-SFT-Agentic-v4`, Oct 2026):
   Measures Base Inkling-2-Mini at:
     - effort="none", passes=3 (0 verbal thinking — direct tool call)
     - effort="none", passes=6 (OOD 6 loops on Base)
     - effort="low",  passes=3 (verbal interleaved thinking -> tool call)
   Grading exact tool name + JSON arguments match (deterministic AST/dict check),
   plus avg output tokens and wall-clock latency per turn.

2. Real-World Reasoning (`HuggingFaceH4/MATH-500` + `livebench/reasoning`):
   Measures Base Inkling-2-Mini at effort="none" (passes=3, passes=6) vs effort="low" (passes=3).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ft_inkling.probe_latent_loop import set_loop_passes


def parse_inkling_tool_calls(raw_text: str) -> list[dict[str, Any]]:
    """Parse native Inkling-2 `<|content_invoke_tool_json|>{...}<|end_message|>` tool calls."""
    calls: list[dict[str, Any]] = []
    # Split cleanly between <|content_invoke_tool_json|> and <|end_message|> (handles nested JSON dicts!)
    for m in re.finditer(r"<\|content_invoke_tool_json\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)", raw_text, flags=re.DOTALL):
        blob = m.group(1).strip()
        try:
            obj = json.loads(blob)
            name = obj.get("name")
            args = obj.get("args", obj.get("arguments", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    pass
            if name:
                calls.append({"name": str(name), "args": args if isinstance(args, dict) else {}})
        except Exception:
            continue
    return calls


def normalize_val(v: Any) -> Any:
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, dict):
        return {str(k).lower(): normalize_val(val) for k, val in v.items()}
    if isinstance(v, list):
        return [normalize_val(x) for x in v]
    return v


def grade_tool_turn(pred_calls: list[dict[str, Any]], gold_calls: list[dict[str, Any]]) -> dict[str, int]:
    if not pred_calls:
        return {"parsed": 0, "name_ok": 0, "keys_ok": 0, "exact_ok": 0}
    p0 = pred_calls[0]
    g0 = gold_calls[0]
    name_ok = int(p0["name"].strip().lower() == g0["name"].strip().lower())
    p_args = normalize_val(p0["args"]) if isinstance(p0["args"], dict) else {}
    g_args = normalize_val(g0["args"]) if isinstance(g0["args"], dict) else {}
    keys_ok = int(name_ok and set(p_args.keys()) == set(g_args.keys()))
    exact_ok = int(name_ok and p_args == g_args)
    return {"parsed": 1, "name_ok": name_ok, "keys_ok": keys_ok, "exact_ok": exact_ok}


def load_agentic_eval_turns(n_turns: int = 80) -> list[dict[str, Any]]:
    """Extract held-out multi-turn tool-calling turns (offset from start so train/eval stay disjoint)."""
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"
    from datasets import load_dataset

    ds = load_dataset("nvidia/Nemotron-SFT-Agentic-v4", split="tool_calling", streaming=True)
    turns: list[dict[str, Any]] = []
    skipped = 0
    for row in ds:
        tools = row.get("tools") or []
        msgs = row.get("messages") or []
        if not tools or len(tools) < 2 or len(tools) > 12:
            continue
        # Walk conversation and pick assistant turns that make a single clean tool call AND have reasoning_content
        history: list[dict[str, Any]] = []
        for m in msgs:
            role = m.get("role")
            if role == "assistant":
                tcs = m.get("tool_calls") or []
                rc = (m.get("reasoning_content") or "").strip()
                if len(tcs) == 1 and rc and len(history) >= 1:
                    fn = tcs[0].get("function") or {}
                    name = fn.get("name")
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        parsed_args = None
                    if name and isinstance(parsed_args, dict):
                        # Keep clean prompt length compact (history + tool schemas)
                        hist_words = sum(len(str(x.get("content", "")).split()) for x in history)
                        tools_chars = len(json.dumps(tools))
                        if hist_words <= 450 and tools_chars <= 5000:
                            # Use first clean rows strictly as HELD-OUT EVAL (training skips first 500 rows!)
                            turns.append({
                                "history": list(history),
                                "tools": tools,
                                "gold_calls": [{"name": name, "args": parsed_args}],
                                "turn_idx": len(history),
                                "gold_reasoning_words": len(rc.split()),
                            })
                            break
                # Append assistant turn to history with parsed dict arguments (required by Inkling-2 chat_template)
                clean_m: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
                if tcs:
                    canon_tcs = []
                    bad_tc = False
                    for tc in tcs:
                        fn_i = dict(tc.get("function") or {})
                        ra = fn_i.get("arguments", {})
                        if isinstance(ra, str):
                            try:
                                ra = json.loads(ra)
                            except Exception:
                                bad_tc = True
                                break
                        if not isinstance(ra, dict):
                            bad_tc = True
                            break
                        fn_i["arguments"] = ra
                        tc_obj: dict[str, Any] = {"type": "function", "function": fn_i}
                        if tc.get("id"):
                            tc_obj["id"] = tc["id"]
                        canon_tcs.append(tc_obj)
                    if bad_tc:
                        break
                    clean_m["tool_calls"] = canon_tcs
                history.append(clean_m)
            elif role == "system":
                if (m.get("content") or "").strip():
                    history.append({"role": "system", "content": m["content"]})
            elif role == "user":
                history.append({"role": "user", "content": m.get("content") or ""})
            elif role == "tool":
                t_msg: dict[str, Any] = {"role": "tool", "content": str(m.get("content") or "")}
                if m.get("tool_call_id"):
                    t_msg["tool_call_id"] = m["tool_call_id"]
                if m.get("name"):
                    t_msg["name"] = m["name"]
                history.append(t_msg)
        if len(turns) >= n_turns:
            break
    print(f"[data] Loaded {len(turns)} held-out multi-turn tool-calling turns (Nemotron-SFT-Agentic-v4)", flush=True)
    return turns


def load_real_reasoning(n_math: int = 36, n_lb: int = 24) -> list[dict[str, Any]]:
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"
    from datasets import load_dataset

    items: list[dict[str, Any]] = []
    ds_m = load_dataset("HuggingFaceH4/MATH-500", split="test")
    # Stratified levels 2, 3, 4, 5
    by_lvl: dict[int, list[dict[str, Any]]] = {2: [], 3: [], 4: [], 5: []}
    for r in ds_m:
        lv = int(r.get("level", 3))
        if lv in by_lvl and len(by_lvl[lv]) < n_math // 4:
            by_lvl[lv].append({
                "task": f"math_L{lv}",
                "prompt": r["problem"] + "\nPut your final answer inside \\boxed{...}.",
                "gold": str(r["answer"]).strip(),
                "kind": "math",
            })
    for lv in (2, 3, 4, 5):
        items.extend(by_lvl[lv])

    ds_lb = load_dataset("livebench/reasoning", split="test")
    for r in ds_lb:
        turns = r.get("turns") or []
        gt = str(r.get("ground_truth") or "").strip()
        if turns and gt and len(turns[0].split()) <= 350:
            items.append({
                "task": f"lb_{r.get('task', 'reasoning')}",
                "prompt": turns[0] + "\nGive your final answer clearly on the last line.",
                "gold": gt,
                "kind": "lb",
            })
            if sum(1 for x in items if x["kind"] == "lb") >= n_lb:
                break
    print(f"[data] Loaded {len(items)} real reasoning problems ({sum(1 for x in items if x['kind']=='math')} MATH-500 + {sum(1 for x in items if x['kind']=='lb')} LiveBench)", flush=True)
    return items


def norm_math(s: str) -> str:
    s = s.strip()
    s = s.replace("$", "").replace(" ", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return s.rstrip(".")


def extract_boxed(text: str) -> str:
    if "<|content_text|>" in text:
        text = text.split("<|content_text|>")[-1]
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + 7
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    return text[start:i].strip()
                depth -= 1
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def check_real_answer(raw_text: str, gold: str, kind: str) -> int:
    if kind == "math":
        pred = extract_boxed(raw_text)
        return int(norm_math(pred) == norm_math(gold))
    else:
        txt = raw_text.split("<|content_text|>")[-1].strip() if "<|content_text|>" in raw_text else raw_text.strip()
        g = re.sub(r"\s+", " ", gold.strip().lower())
        last_lines = "\n".join(txt.splitlines()[-3:]).lower()
        return int(g in re.sub(r"\s+", " ", last_lines))


@torch.no_grad()
def eval_tool_turns(
    model, tokenizer, turns: list[dict[str, Any]], *, num_passes: int, effort: str, max_new_tokens: int, batch_size: int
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
    totals = {"parsed": 0, "name_ok": 0, "keys_ok": 0, "exact_ok": 0}
    toks_list: list[int] = []
    samples = []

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
                    reasoning_effort=effort,
                )
            except Exception:
                # Fallback if a tool schema has an unusual field
                p = tokenizer.apply_chat_template(
                    tr["history"],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort=effort,
                )
            if not p.endswith("<|message_model|>"):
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
            if len(samples) < 3:
                samples.append({"gold": tr["gold_calls"], "pred": pred, "sc": sc, "toks": len(trimmed), "raw": txt[:260]})

    elapsed = time.time() - t0
    n = max(len(turns), 1)
    res = {
        "bench": "nemotron_agentic_v4",
        "passes": num_passes,
        "effort": effort,
        "n": len(turns),
        "parsed": round(totals["parsed"] / n, 4),
        "name_acc": round(totals["name_ok"] / n, 4),
        "keys_acc": round(totals["keys_ok"] / n, 4),
        "exact_acc": round(totals["exact_ok"] / n, 4),
        "mean_toks": round(sum(toks_list) / n, 1),
        "sec_per_turn": round(elapsed / n, 3),
        "samples": samples,
    }
    print(
        f"[TOOL passes={num_passes} effort={effort:4s}] parsed={res['parsed']*100:5.1f}% | "
        f"name={res['name_acc']*100:5.1f}% | keys={res['keys_acc']*100:5.1f}% | exact={res['exact_acc']*100:5.1f}% | "
        f"toks={res['mean_toks']:5.1f} | {res['sec_per_turn']:.2f}s/turn",
        flush=True,
    )
    if samples:
        print(f"  [SAMPLE0] gold={samples[0]['gold']} | pred={samples[0]['pred']} | raw={samples[0]['raw']!r}", flush=True)
    return res


@torch.no_grad()
def eval_real_reasoning(
    model, tokenizer, items: list[dict[str, Any]], *, num_passes: int, effort: str, max_new_tokens: int, batch_size: int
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
    m_ok, m_n, lb_ok, lb_n = 0, 0, 0, 0
    toks_list: list[int] = []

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
    res = {
        "bench": "math500_livebench",
        "passes": num_passes,
        "effort": effort,
        "math500_acc": round(m_ok / max(m_n, 1), 4),
        "livebench_acc": round(lb_ok / max(lb_n, 1), 4),
        "overall_acc": round((m_ok + lb_ok) / max(m_n + lb_n, 1), 4),
        "mean_toks": round(sum(toks_list) / max(len(toks_list), 1), 1),
        "sec_per_q": round(elapsed / max(len(items), 1), 3),
    }
    print(
        f"[REAL passes={num_passes} effort={effort:4s}] MATH-500={res['math500_acc']*100:5.1f}% | "
        f"LiveBench={res['livebench_acc']*100:5.1f}% | overall={res['overall_acc']*100:5.1f}% | "
        f"toks={res['mean_toks']:5.1f} | {res['sec_per_q']:.2f}s/q",
        flush=True,
    )
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--out", default="/outputs/reports/probe_realworld_cot_gap_v1.json")
    args = ap.parse_args()

    t0 = time.time()
    tool_turns = load_agentic_eval_turns(n_turns=40)
    real_items = load_real_reasoning(n_math=36, n_lb=24)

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
    print("\n=== 1. MULTI-TURN TOOL-CALLING (Nemotron-SFT-Agentic-v4, n=40) ===", flush=True)
    results.append(eval_tool_turns(model, tokenizer, tool_turns, num_passes=3, effort="none", max_new_tokens=160, batch_size=4))
    results.append(eval_tool_turns(model, tokenizer, tool_turns, num_passes=6, effort="none", max_new_tokens=160, batch_size=4))
    results.append(eval_tool_turns(model, tokenizer, tool_turns, num_passes=3, effort="low", max_new_tokens=640, batch_size=4))

    print("\n=== 2. REAL REASONING (MATH-500 L2-5 + LiveBench Reasoning, n=60) ===", flush=True)
    results.append(eval_real_reasoning(model, tokenizer, real_items, num_passes=3, effort="none", max_new_tokens=160, batch_size=10))
    results.append(eval_real_reasoning(model, tokenizer, real_items, num_passes=6, effort="none", max_new_tokens=160, batch_size=10))
    results.append(eval_real_reasoning(model, tokenizer, real_items, num_passes=3, effort="low", max_new_tokens=1024, batch_size=10))

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "results": results}, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved to {out_p} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
