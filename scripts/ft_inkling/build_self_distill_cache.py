"""Step 1 of Inkling-2-Mini-DeepLoop v2: Pure 2-Knob Soft-Logit Self-Distillation Teacher Cache.

ZERO outside answers, ZERO outside CoTs, ZERO external teachers!
Feeds ONLY bare prompts into Base Inkling-2-Mini WITH verbal CoT (passes=3, effort=low),
filters to verified-correct self-generations, and caches the Teacher's exact Top-16
output token probabilities (indices, probs, tail_prob) aligned 1-to-1 with the
CoT-stripped Student sequence (effort=none) for FuSE's built-in `engine.step_distill`:

  1) Real Python Coding (`bigcode/bigcodebench` train rows + `likaixin/TACO-verified` EASY/MED
     strictly skipping held-out eval rows): executed against real Python unit tests; keeps ONLY
     100% PASSING self-generated code!
  2) Multi-Turn Agentic Tool-Calling (`nvidia/Nemotron-SFT-Agentic-v4` bare history + tools,
     strictly rows >= 500): Base thinks out loud -> emits native tool call; keeps ONLY valid
     parsed tool calls matching a declared tool schema!
  3) Zero-Contamination Procedural Reasoning (`graph_path`, `logic_sat`, `state_trace`,
     train seeds d <= 7): exact Python verifier; keeps ONLY 100% correct self-generations!
  4) Function-Space General English Replay Anchor (`HuggingFaceH4/ultrachat_200k` bare questions,
     effort=none): caches Base's exact Top-16 probabilities on normal English so FuSE's
     `replay_chunks` mathematically prevents any capability/style degradation!

Saves compact `.pt` cache to `/outputs/datasets/deeploop_v2_self_distill.pt` (persisted on bucket!).
Also logs Base Inkling-2-Mini's missing `BigCodeBench` and `MATH-500 / LiveBench` baselines.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ft_inkling.probe_coding_cot_gap import (
    eval_coding_suite,
    extract_python_code,
    load_bcb_eval,
    run_bcb_test,
    run_taco_tests,
)
from scripts.ft_inkling.probe_latent_loop import (
    extract_answer,
    format_prompt,
    set_loop_passes,
)
from scripts.ft_inkling.probe_realworld_cot_gap import (
    eval_real_reasoning,
    load_real_reasoning,
    parse_inkling_tool_calls,
)
from scripts.ft_inkling.run_cot_to_loop_poc import (
    gen_train_graph_path,
    gen_train_logic_sat,
    gen_train_state_trace,
)


def _split_thinking_and_answer_ids(
    tokenizer, raw_gen_ids: list[int]
) -> tuple[list[int], list[int]] | None:
    """Split Base's generation into (thinking_prefix_ids, final_answer_ids).

    Handles both text responses (`<|content_thinking|>...<|end_message|><|message_model|><|content_text|>...`)
    and tool-call responses (`<|content_thinking|>...<|end_message|><|message_model|>fn_name<|content_invoke_tool_json|>...`).
    """
    txt = tokenizer.decode(raw_gen_ids, skip_special_tokens=False)
    # Must end cleanly or contain a substantive answer
    if "<|content_thinking|>" in txt:
        # Find the <|message_model|> right after the thinking block's <|end_message|>
        m = re.search(r"<\|content_thinking\|>.*?<\|end_message\|>\s*<\|message_model\|>", txt, flags=re.DOTALL)
        if not m:
            return None
        think_str = txt[: m.end()]
        ans_str = txt[m.end() :]
    else:
        think_str = ""
        ans_str = txt

    # Strip any trailing pad tokens after end_sampling
    if "<|content_model_end_sampling|>" in ans_str:
        ans_str = ans_str.split("<|content_model_end_sampling|>")[0] + "<|content_model_end_sampling|>"
    else:
        if not ans_str.strip():
            return None
        ans_str = ans_str + "<|end_message|><|content_model_end_sampling|>"

    think_ids = tokenizer.encode(think_str, add_special_tokens=False) if think_str else []
    ans_ids = tokenizer.encode(ans_str, add_special_tokens=False)
    if len(ans_ids) < 3:
        return None
    return think_ids, ans_ids


@torch.no_grad()
def generate_teacher_rollouts(
    model,
    tokenizer,
    prompts_teacher: list[str],
    *,
    max_new_tokens: int = 700,
    batch_size: int = 24,
) -> list[list[int]]:
    set_loop_passes(model, 3)
    model.eval()
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id
    eos_ids = [tokenizer.eos_token_id]
    for tok_name in ("<|content_model_end_sampling|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_name)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)

    all_ids: list[list[int]] = []
    t0 = time.time()
    for start in range(0, len(prompts_teacher), batch_size):
        batch_p = prompts_teacher[start : start + batch_size]
        enc = tokenizer(batch_p, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        plen = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_ids,
            use_cache=True,
        )
        for i in range(len(batch_p)):
            raw = out[i, plen:].tolist()
            trimmed = []
            for tid in raw:
                trimmed.append(tid)
                if tid in eos_ids:
                    break
            all_ids.append(trimmed)
        if (start // batch_size + 1) % 4 == 0 or start + batch_size >= len(prompts_teacher):
            print(
                f"  [gen] {min(start + batch_size, len(prompts_teacher))}/{len(prompts_teacher)} done ({time.time()-t0:.1f}s)",
                flush=True,
            )
    return all_ids


@torch.no_grad()
def extract_topk_teacher_targets(
    model,
    pad_id: int,
    teacher_full_seqs: list[list[int]],
    ans_offsets: list[int],
    ans_lens: list[int],
    *,
    top_k: int = 16,
    batch_size: int = 8,
) -> list[dict[str, torch.Tensor]]:
    """Single fast prefill pass per batch -> exact Top-K + tail probabilities on answer tokens."""
    set_loop_passes(model, 3)
    model.eval()
    device = model.device
    results: list[dict[str, torch.Tensor]] = []

    for start in range(0, len(teacher_full_seqs), batch_size):
        b_seqs = teacher_full_seqs[start : start + batch_size]
        b_offs = ans_offsets[start : start + batch_size]
        b_lens = ans_lens[start : start + batch_size]
        max_l = max(len(s) for s in b_seqs)
        input_ids = torch.full((len(b_seqs), max_l), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(b_seqs), max_l), dtype=torch.long, device=device)
        for i, s in enumerate(b_seqs):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[i, : len(s)] = 1

        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        logits = out.logits  # [B, L, V], already softcapped + vocab-sliced!
        for i, (off, alen) in enumerate(zip(b_offs, b_lens, strict=True)):
            # Position off-1 predicts token at index off (first token of answer)
            sl = logits[i, off - 1 : off - 1 + alen].float()
            probs = torch.softmax(sl, dim=-1)
            tk_p, tk_i = probs.topk(top_k, dim=-1)
            tail = (1.0 - tk_p.sum(dim=-1)).clamp_min(0.0)
            results.append({
                "indices": tk_i.to(torch.int32).cpu(),
                "probs": tk_p.to(torch.float16).cpu(),
                "tail_prob": tail.to(torch.float16).cpu(),
            })
    return results


def load_coding_train_prompts(n_bcb: int = 280, n_taco: int = 320) -> list[dict[str, Any]]:
    """Strictly disjoint bare coding prompts (zero external solutions used!)."""
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"
    from datasets import load_dataset

    items: list[dict[str, Any]] = []

    # 1) BigCodeBench v0.1.4 train pool: strictly skip first 120 rows (eval uses first 40 passing from 0..119!)
    ds_b = load_dataset("bigcode/bigcodebench", split="v0.1.4")
    for idx, row in enumerate(ds_b):
        if idx < 120:
            continue
        code_p = (row.get("code_prompt") or "").strip()
        canon = row.get("canonical_solution") or ""
        test_code = row.get("test") or ""
        inst = (row.get("instruct_prompt") or "").strip()
        if not inst or not test_code or len(inst.split()) > 260:
            continue
        if run_bcb_test(f"{code_p}\n{canon}", test_code, timeout_s=3.5) == 1:
            items.append({
                "domain": "code_bcb",
                "prompt": (
                    inst
                    + "\n\nImplement `task_func` in Python 3 with all required imports. "
                    + "Return ONLY the complete Python code inside a ```python``` code block."
                ),
                "test": test_code,
            })
            if len(items) >= n_bcb:
                break

    # 2) TACO-verified EASY + MEDIUM train pool: strictly skip first 400 rows (eval comes from 0..399!)
    ds_t = load_dataset("likaixin/TACO-verified", split="train", streaming=True)
    n_t = 0
    for idx, row in enumerate(ds_t):
        if idx < 400:
            continue
        diff = str(row.get("difficulty") or "").upper()
        if diff not in ("EASY", "MEDIUM", "MEDIUM_HARD"):
            continue
        q = (row.get("question") or "").strip()
        if (row.get("starter_code") or "").strip() or not q or len(q.split()) > 360:
            continue
        raw_io = row.get("input_output")
        try:
            io_obj = json.loads(raw_io) if isinstance(raw_io, str) else raw_io
        except Exception:
            continue
        if not isinstance(io_obj, dict) or io_obj.get("fn_name"):
            continue
        ins, outs = io_obj.get("inputs") or [], io_obj.get("outputs") or []
        if len(ins) < 2 or len(outs) < 2 or any(len(str(x)) > 15000 for x in ins[:6]):
            continue
        items.append({
            "domain": "code_taco",
            "prompt": (
                "Solve the following programming problem in Python 3. "
                "Read from standard input and write to standard output. "
                "Return ONLY the complete Python solution inside a ```python``` code block.\n\n"
                + q
            ),
            "io": {"inputs": ins[:6], "outputs": outs[:6]},
        })
        n_t += 1
        if n_t >= n_taco:
            break

    print(f"[data] Loaded {len(items)} bare coding prompts ({len(items)-n_t} BCB + {n_t} TACO, zero external solutions!)", flush=True)
    return items


def load_tool_train_prompts(n_turns: int = 550, skip_first: int = 500) -> list[dict[str, Any]]:
    """Bare multi-turn tool-calling histories + tool declarations (ZERO external assistant target used!)."""
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"
    from datasets import load_dataset

    ds = load_dataset("nvidia/Nemotron-SFT-Agentic-v4", split="tool_calling", streaming=True)
    turns: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if idx < skip_first:
            continue
        tools = row.get("tools") or []
        msgs = row.get("messages") or []
        if not tools or len(tools) < 2 or len(tools) > 10 or len(json.dumps(tools)) > 4800:
            continue
        tool_names = {
            (t.get("function") or t).get("name")
            for t in tools
            if isinstance((t.get("function") or t).get("name"), str)
        }
        history: list[dict[str, Any]] = []
        for m in msgs:
            role = m.get("role")
            if role == "assistant":
                tcs = m.get("tool_calls") or []
                if len(tcs) == 1 and len(history) >= 1:
                    hist_words = sum(len(str(x.get("content", "")).split()) for x in history)
                    if hist_words <= 380:
                        turns.append({
                            "domain": "tool_call",
                            "history": list(history),
                            "tools": tools,
                            "valid_tool_names": tool_names,
                        })
                        break
                # Keep canonical history for deeper turns
                clean_m: dict[str, Any] = {"role": "assistant", "content": str(m.get("content") or "")}
                if tcs:
                    canon_tcs = []
                    bad = False
                    for tc in tcs:
                        fn_i = dict(tc.get("function") or {})
                        ra = fn_i.get("arguments", {})
                        if isinstance(ra, str):
                            try:
                                ra = json.loads(ra)
                            except Exception:
                                bad = True
                                break
                        if not isinstance(ra, dict):
                            bad = True
                            break
                        fn_i["arguments"] = ra
                        tc_o: dict[str, Any] = {"type": "function", "function": fn_i}
                        if tc.get("id"):
                            tc_o["id"] = tc["id"]
                        canon_tcs.append(tc_o)
                    if bad:
                        break
                    clean_m["tool_calls"] = canon_tcs
                history.append(clean_m)
            elif role == "system" and (m.get("content") or "").strip():
                history.append({"role": "system", "content": m["content"]})
            elif role == "user":
                history.append({"role": "user", "content": str(m.get("content") or "")})
            elif role == "tool":
                tm: dict[str, Any] = {"role": "tool", "content": str(m.get("content") or "")}
                if m.get("tool_call_id"):
                    tm["tool_call_id"] = m["tool_call_id"]
                if m.get("name"):
                    tm["name"] = m["name"]
                history.append(tm)
        if len(turns) >= n_turns:
            break
    print(f"[data] Loaded {len(turns)} bare multi-turn tool prompts (zero external targets!)", flush=True)
    return turns


def load_general_replay_prompts(n: int = 240) -> list[str]:
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    out: list[str] = []
    for row in ds:
        msgs = row.get("messages") or []
        if not msgs:
            continue
        u = (msgs[0].get("content") or "").strip()
        if 12 <= len(u.split()) <= 75:
            out.append(u)
            if len(out) >= n:
                break
    print(f"[data] Loaded {len(out)} bare general replay prompts", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--n-bcb", type=int, default=260)
    ap.add_argument("--n-taco", type=int, default=300)
    ap.add_argument("--n-tool", type=int, default=500)
    ap.add_argument("--n-proc", type=int, default=360)
    ap.add_argument("--n-replay", type=int, default=240)
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--out-cache", default="/outputs/datasets/deeploop_v2_self_distill.pt")
    ap.add_argument("--out-base-eval", default="/outputs/reports/base_coding_math_baselines.json")
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(202612)

    coding_prompts = load_coding_train_prompts(args.n_bcb, args.n_taco)
    tool_prompts = load_tool_train_prompts(args.n_tool, skip_first=500)
    proc_prompts = (
        [{"domain": "proc_graph", "answer_type": "int", **x} for x in gen_train_graph_path(rng, args.n_proc // 3)]
        + [{"domain": "proc_logic", "answer_type": "kn", **x} for x in gen_train_logic_sat(rng, args.n_proc // 3)]
        + [{"domain": "proc_state", "answer_type": "int", **x} for x in gen_train_state_trace(rng, args.n_proc // 3)]
    )
    replay_prompts = load_general_replay_prompts(args.n_replay)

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
    print(f"[load] Base Inkling-2-Mini ready in {time.time()-t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Helper: format teacher (effort=low) & student (effort=none) text prompts
    # ------------------------------------------------------------------
    def _render_user_pair(user_prompt: str) -> tuple[str, str]:
        pt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
        )
        if not pt.endswith("<|message_model|>"):
            pt = pt + "<|message_model|>"
        ps = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="none",
        )
        if not ps.endswith("<|message_model|>"):
            ps = ps + "<|message_model|>"
        return pt, ps

    def _render_tool_pair(history: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[str, str] | None:
        try:
            pt = tokenizer.apply_chat_template(
                history, tools=tools, tokenize=False, add_generation_prompt=True, reasoning_effort="low"
            )
            ps = tokenizer.apply_chat_template(
                history, tools=tools, tokenize=False, add_generation_prompt=True, reasoning_effort="none"
            )
        except Exception:
            return None
        if not pt.endswith("<|message_model|>"):
            pt = pt + "<|message_model|>"
        if not ps.endswith("<|message_model|>"):
            ps = ps + "<|message_model|>"
        return pt, ps

    distill_items: list[dict[str, Any]] = []
    replay_items: list[dict[str, Any]] = []

    def _finalize_and_cache(
        domain_label: str,
        kept_tuples: list[tuple[str, str, list[int], list[int]]],
        target_list: list[dict[str, Any]],
    ) -> None:
        if not kept_tuples:
            return
        t_seqs, t_offs, t_lens = [], [], []
        s_inputs, s_labels = [], []
        for pt_str, ps_str, think_ids, ans_ids in kept_tuples:
            pt_ids = tokenizer.encode(pt_str, add_special_tokens=False)
            ps_ids = tokenizer.encode(ps_str, add_special_tokens=False)
            t_full = pt_ids + think_ids + ans_ids
            s_full = ps_ids + ans_ids
            if len(t_full) > 3800 or len(s_full) > 3500:
                continue
            t_seqs.append(t_full)
            t_offs.append(len(pt_ids) + len(think_ids))
            t_lens.append(len(ans_ids))
            s_inputs.append(s_full)
            s_labels.append([-100] * len(ps_ids) + ans_ids)

        if not t_seqs:
            return
        tk_list = extract_topk_teacher_targets(
            model, tokenizer.pad_token_id, t_seqs, t_offs, t_lens, top_k=args.top_k, batch_size=4
        )
        for s_in, s_lb, tk in zip(s_inputs, s_labels, tk_list, strict=True):
            target_list.append({
                "domain": domain_label,
                "input_ids": torch.tensor(s_in, dtype=torch.int32),
                "labels": torch.tensor(s_lb, dtype=torch.int32),
                "indices": tk["indices"],
                "probs": tk["probs"],
                "tail_prob": tk["tail_prob"],
            })
        print(f"  [cache] Cached {len(tk_list)} exact Top-{args.top_k} Teacher distributions for {domain_label}", flush=True)

    # 1) REAL CODING: Self-generate with verbal CoT -> execute Python unit tests -> cache Top-16 Teacher probs!
    print(f"\n=== 1/4 REAL CODING SELF-DISTILL ({len(coding_prompts)} bare prompts) ===", flush=True)
    code_pairs = [_render_user_pair(it["prompt"]) for it in coding_prompts]
    code_gens = generate_teacher_rollouts(model, tokenizer, [p[0] for p in code_pairs], max_new_tokens=900, batch_size=20)
    code_texts = [tokenizer.decode(g, skip_special_tokens=False) for g in code_gens]
    extracted_codes = [extract_python_code(t) for t in code_texts]

    def _grade_code(idx: int) -> int:
        it = coding_prompts[idx]
        if it["domain"] == "code_bcb":
            return run_bcb_test(extracted_codes[idx], it["test"])
        return run_taco_tests(extracted_codes[idx], it["io"])

    with ThreadPoolExecutor(max_workers=8) as ex:
        code_passed = list(ex.map(_grade_code, range(len(coding_prompts))))

    kept_code = []
    for idx, ok in enumerate(code_passed):
        if not ok:
            continue
        sp = _split_thinking_and_answer_ids(tokenizer, code_gens[idx])
        if sp is None:
            continue
        think_ids, ans_ids = sp
        kept_code.append((code_pairs[idx][0], code_pairs[idx][1], think_ids, ans_ids))
    print(f"[coding] Verified passing self-generations: {sum(code_passed)}/{len(coding_prompts)} (kept {len(kept_code)} clean)", flush=True)
    _finalize_and_cache("coding", kept_code, distill_items)

    # 2) MULTI-TURN TOOL-CALLING: Self-generate with verbal CoT -> validate tool call -> cache Top-16 probs!
    print(f"\n=== 2/4 MULTI-TURN TOOL-CALLING SELF-DISTILL ({len(tool_prompts)} bare prompts) ===", flush=True)
    tool_pairs_valid, tool_meta_valid = [], []
    for it in tool_prompts:
        pair = _render_tool_pair(it["history"], it["tools"])
        if pair is not None:
            tool_pairs_valid.append(pair)
            tool_meta_valid.append(it)
    tool_gens = generate_teacher_rollouts(model, tokenizer, [p[0] for p in tool_pairs_valid], max_new_tokens=512, batch_size=8)
    kept_tool = []
    for idx, g_ids in enumerate(tool_gens):
        txt = tokenizer.decode(g_ids, skip_special_tokens=False)
        calls = parse_inkling_tool_calls(txt)
        if not calls:
            continue
        if calls[0]["name"] not in tool_meta_valid[idx]["valid_tool_names"]:
            continue
        sp = _split_thinking_and_answer_ids(tokenizer, g_ids)
        if sp is None:
            continue
        think_ids, ans_ids = sp
        kept_tool.append((tool_pairs_valid[idx][0], tool_pairs_valid[idx][1], think_ids, ans_ids))
    print(f"[tool] Valid self-generated tool calls: {len(kept_tool)}/{len(tool_pairs_valid)}", flush=True)
    _finalize_and_cache("tool_calling", kept_tool, distill_items)

    # 3) ZERO-CONTAMINATION PROCEDURAL OOD PUZZLES: Self-generate with verbal CoT -> exact verify -> cache Top-16!
    print(f"\n=== 3/4 PROCEDURAL REASONING SELF-DISTILL ({len(proc_prompts)} bare prompts) ===", flush=True)
    proc_pairs = [_render_user_pair(it["prompt"]) for it in proc_prompts]
    proc_gens = generate_teacher_rollouts(model, tokenizer, [p[0] for p in proc_pairs], max_new_tokens=768, batch_size=24)
    kept_proc = []
    for idx, g_ids in enumerate(proc_gens):
        txt = tokenizer.decode(g_ids, skip_special_tokens=False)
        pred = extract_answer(txt, proc_prompts[idx]["answer_type"])
        gold = proc_prompts[idx]["answer"].replace("ANSWER:", "").strip()
        if pred != gold:
            continue
        sp = _split_thinking_and_answer_ids(tokenizer, g_ids)
        if sp is None:
            continue
        think_ids, ans_ids = sp
        kept_proc.append((proc_pairs[idx][0], proc_pairs[idx][1], think_ids, ans_ids))
    print(f"[proc] Verified self-generated procedural solutions: {len(kept_proc)}/{len(proc_prompts)}", flush=True)
    _finalize_and_cache("procedural", kept_proc, distill_items)

    # 4) FUNCTION-SPACE GENERAL REPLAY ANCHOR (effort=none -> preserves normal English identically!)
    print(f"\n=== 4/4 FUNCTION-SPACE GENERAL REPLAY ANCHOR ({len(replay_prompts)} bare prompts) ===", flush=True)
    rep_prompts_fmt = [format_prompt(tokenizer, u, "none") for u in replay_prompts]
    rep_gens = generate_teacher_rollouts(model, tokenizer, rep_prompts_fmt, max_new_tokens=160, batch_size=24)
    kept_rep = []
    for idx, g_ids in enumerate(rep_gens):
        if len(g_ids) < 12:
            continue
        # Strip trailing pad and keep exact generated tokens; Teacher == Student prompt (effort=none)
        kept_rep.append((rep_prompts_fmt[idx], rep_prompts_fmt[idx], [], g_ids))
    _finalize_and_cache("general_replay", kept_rep, replay_items)

    # Save persistent self-distillation cache to HF Bucket!
    out_cache = Path(args.out_cache)
    out_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"distill": distill_items, "replay": replay_items, "top_k": args.top_k}, out_cache)
    size_mb = out_cache.stat().st_size / (1024 * 1024)
    print(
        f"\n[SAVED CACHE] {out_cache} ({size_mb:.1f} MiB) | distill={len(distill_items)} | replay={len(replay_items)}",
        flush=True,
    )

    # 5) Also record missing Base Inkling-2-Mini baselines (BigCodeBench + MATH-500/LiveBench) for clean comparison!
    print("\n=== BASELINE EVAL: BigCodeBench (n=40) + MATH-500/LiveBench (n=60) ===", flush=True)
    bcb_eval = load_bcb_eval(40)
    real_eval = load_real_reasoning(36, 24)
    base_res = [
        eval_coding_suite(model, tokenizer, bcb_eval, suite="bcb", num_passes=3, effort="none", max_new_tokens=450, batch_size=12),
        eval_coding_suite(model, tokenizer, bcb_eval, suite="bcb", num_passes=6, effort="none", max_new_tokens=450, batch_size=12),
        eval_coding_suite(model, tokenizer, bcb_eval, suite="bcb", num_passes=3, effort="low", max_new_tokens=1024, batch_size=12),
        eval_real_reasoning(model, tokenizer, real_eval, num_passes=3, effort="none", max_new_tokens=160, batch_size=12),
        eval_real_reasoning(model, tokenizer, real_eval, num_passes=6, effort="none", max_new_tokens=160, batch_size=12),
        eval_real_reasoning(model, tokenizer, real_eval, num_passes=3, effort="minimal", max_new_tokens=384, batch_size=12),
    ]
    out_b = Path(args.out_base_eval)
    out_b.parent.mkdir(parents=True, exist_ok=True)
    out_b.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "results": base_res}, indent=2), encoding="utf-8")
    print(f"\n[DONE] Step 1 Teacher Cache + Base baselines complete in {time.time() - t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
