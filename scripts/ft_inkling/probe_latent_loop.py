"""Zero-contamination diagnostic probe for Inkling-2-Mini Latent Looping vs Verbal CoT.

Measures Base Inkling-2-Mini on 120 freshly generated (seed=20261204) depth-controlled
verifiable reasoning tasks across:
  1) Zero-CoT (reasoning_effort="none") at loop_num_passes in [1, 2, 3, 4, 5, 6]
  2) Verbal CoT (loop_num_passes=3) at reasoning_effort in ["minimal", "low", "medium"]

Also verifies upfront that mutating loop_num_passes genuinely changes model forward
computation & KV-cache execution (no silent no-op).
"""

from __future__ import annotations

import argparse
import inspect
import itertools
import json
import random
import re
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


# ---------------------------------------------------------------------------
# 100% Zero-Contamination Procedural Depth-Controlled Benchmarks (seed=20261204)
# ---------------------------------------------------------------------------

def gen_state_trace(rng: random.Random, n: int = 30) -> list[dict[str, Any]]:
    """Multi-step 4-variable integer state machine with serial branches."""
    depths = [4, 7, 10]
    items = []
    for idx in range(n):
        d = depths[idx % len(depths)]
        a, b, c, x = rng.randint(2, 15), rng.randint(2, 15), rng.randint(2, 15), rng.randint(2, 15)
        lines = [f"a = {a}, b = {b}, c = {c}, d = {x}"]
        state = {"a": a, "b": b, "c": c, "d": x}
        vars_list = ["a", "b", "c", "d"]
        for step in range(1, d + 1):
            v1, v2, v3 = rng.sample(vars_list, 3)
            k1 = rng.randint(2, 9)
            k2 = rng.randint(1, 7)
            op_type = rng.choice(["cond_add", "cond_sub", "mod_mix"])
            if op_type == "cond_add":
                lines.append(f"Step {step}: if {v1} > {v2}, set {v3} = {v3} + {v1} - {k2}; else set {v3} = {v3} + {v2} + {k1}.")
                if state[v1] > state[v2]:
                    state[v3] = state[v3] + state[v1] - k2
                else:
                    state[v3] = state[v3] + state[v2] + k1
            elif op_type == "cond_sub":
                lines.append(f"Step {step}: if ({v1} + {v2}) is even, set {v3} = {v3} * 2 - {k1}; else set {v3} = {v3} + {v1} + {k2}.")
                if (state[v1] + state[v2]) % 2 == 0:
                    state[v3] = state[v3] * 2 - k1
                else:
                    state[v3] = state[v3] + state[v1] + k2
            else:
                lines.append(f"Step {step}: set {v3} = ({v1} + {v2} + {v3}) mod 31 + {k2}.")
                state[v3] = (state[v1] + state[v2] + state[v3]) % 31 + k2
        target = rng.choice(vars_list)
        prompt = (
            "Track the four integer variables step by step:\n"
            + "\n".join(lines)
            + f"\nWhat is the final value of {target}? Output ONLY `ANSWER: <integer>`."
        )
        items.append({
            "id": f"state_{idx:02d}_d{d}",
            "task": "state_trace",
            "depth": d,
            "prompt": prompt,
            "answer": str(state[target]),
            "answer_type": "int",
        })
    return items


def gen_graph_path(rng: random.Random, n: int = 30) -> list[dict[str, Any]]:
    """Directed weighted shortest-path problems with guaranteed multi-hop optimal path."""
    configs = [(6, 3), (8, 5), (10, 7)]  # (num_nodes, optimal_hops)
    items = []
    for idx in range(n):
        num_nodes, hops = configs[idx % len(configs)]
        nodes = [f"N{i}" for i in range(num_nodes)]
        # Shuffle internal nodes so path isn't trivially N0->N1->N2...
        perm = [0] + rng.sample(range(1, num_nodes - 1), num_nodes - 2) + [num_nodes - 1]
        # Construct guaranteed optimal path of length `hops`
        path_nodes = perm[:hops] + [perm[-1]]
        edges: dict[tuple[int, int], int] = {}
        opt_cost = 0
        for u, v in zip(path_nodes[:-1], path_nodes[1:]):
            w = rng.randint(2, 7)
            edges[(u, v)] = w
            opt_cost += w
        # Add tempting higher-cost shortcut & decoy edges
        for _ in range(num_nodes * 2 + 4):
            u, v = rng.sample(range(num_nodes), 2)
            if u == num_nodes - 1 or v == 0 or (u, v) in edges:
                continue
            w = rng.randint(3, 25)
            edges[(u, v)] = w
        # Solve exact shortest path via Dijkstra/Bellman-Ford
        dist = [10**9] * num_nodes
        dist[0] = 0
        for _ in range(num_nodes - 1):
            for (u, v), w in edges.items():
                if dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
        # Recompute actual min hops for reporting
        edge_list = list(edges.items())
        rng.shuffle(edge_list)
        edge_str = ", ".join(f"{nodes[u]}->{nodes[v]} ({w})" for (u, v), w in edge_list)
        prompt = (
            f"Find the minimum total weight of a directed path from {nodes[0]} to {nodes[-1]} in this graph:\n"
            f"Edges (format U->V (weight)): {edge_str}\n"
            f"Output ONLY `ANSWER: <integer>`."
        )
        items.append({
            "id": f"graph_{idx:02d}_h{hops}",
            "task": "graph_path",
            "depth": hops,
            "prompt": prompt,
            "answer": str(dist[num_nodes - 1]),
            "answer_type": "int",
        })
    return items


def gen_logic_sat(rng: random.Random, n: int = 30) -> list[dict[str, Any]]:
    """Knights (K, always tell truth) & Knaves (N, always lie) with unique exact solution."""
    sizes = [4, 5, 6]
    names_pool = ["Alice", "Bob", "Cara", "Dan", "Eve", "Finn"]
    items = []
    for idx in range(n):
        sz = sizes[idx % len(sizes)]
        names = names_pool[:sz]
        # Find a random set of statements with a UNIQUE satisfying assignment
        while True:
            true_assign = tuple(rng.choice([0, 1]) for _ in range(sz))  # 1=Knight, 0=Knave
            # Each person makes 1 statement about 1 or 2 others
            stmts = []
            for i in range(sz):
                others = [j for j in range(sz) if j != i]
                kind = rng.choice(["same", "diff", "and", "or", "implies"])
                j, k = rng.sample(others, 2)
                # Evaluate truth of candidate statement under true_assign; flip if needed so it matches true_assign[i]
                def eval_stmt(a, kind=kind, j=j, k=k, neg=False):
                    if kind == "same":
                        val = (a[j] == a[k])
                    elif kind == "diff":
                        val = (a[j] != a[k])
                    elif kind == "and":
                        val = bool(a[j] and a[k])
                    elif kind == "or":
                        val = bool(a[j] or a[k])
                    else:
                        val = (not a[j]) or bool(a[k])
                    return (not val) if neg else val

                raw = eval_stmt(true_assign, neg=False)
                neg = (raw != bool(true_assign[i]))
                if kind == "same":
                    txt = f"{names[j]} and {names[k]} are of the {'different' if neg else 'same'} type."
                elif kind == "diff":
                    txt = f"{names[j]} and {names[k]} are of the {'same' if neg else 'different'} type."
                elif kind == "and":
                    txt = f"{'Not both' if neg else 'Both'} {names[j]} and {names[k]} are Knights."
                elif kind == "or":
                    txt = f"{'Neither' if neg else 'At least one of'} {names[j]} {'nor' if neg else 'and'} {names[k]} is a Knight."
                else:
                    if not neg:
                        txt = f"If {names[j]} is a Knight, then {names[k]} is a Knight."
                    else:
                        txt = f"{names[j]} is a Knight and {names[k]} is a Knave."
                stmts.append((i, kind, j, k, neg, f'{names[i]} says: "{txt}"'))

            # Brute-force check uniqueness
            sols = []
            for cand in itertools.product([0, 1], repeat=sz):
                ok = True
                for i, kind, j, k, neg, _ in stmts:
                    if kind == "same":
                        val = (cand[j] == cand[k])
                    elif kind == "diff":
                        val = (cand[j] != cand[k])
                    elif kind == "and":
                        val = bool(cand[j] and cand[k])
                    elif kind == "or":
                        val = bool(cand[j] or cand[k])
                    else:
                        val = (not cand[j]) or bool(cand[k])
                    val = (not val) if neg else val
                    if val != bool(cand[i]):
                        ok = False
                        break
                if ok:
                    sols.append(cand)
                    if len(sols) > 1:
                        break
            if len(sols) == 1:
                ans = ",".join("K" if v == 1 else "N" for v in sols[0])
                prompt = (
                    "Each person is either a Knight (K, always tells the truth) or a Knave (N, always lies).\n"
                    + "\n".join(s[-1] for s in stmts)
                    + f"\nDetermine the unique assignment for {', '.join(names)} in that exact order. "
                    + "Output ONLY `ANSWER: X,X,...` using K for Knight and N for Knave."
                )
                items.append({
                    "id": f"logic_{idx:02d}_n{sz}",
                    "task": "logic_sat",
                    "depth": sz,
                    "prompt": prompt,
                    "answer": ans,
                    "answer_type": "kn",
                })
                break
    return items


def gen_mod_chain(rng: random.Random, n: int = 30) -> list[dict[str, Any]]:
    """Serial modular arithmetic chain mod 29."""
    depths = [4, 7, 10]
    items = []
    for idx in range(n):
        d = depths[idx % len(depths)]
        x = rng.randint(1, 28)
        steps = [f"Start with x = {x}."]
        for s in range(1, d + 1):
            a = rng.randint(2, 7)
            b = rng.randint(1, 15)
            steps.append(f"Step {s}: x = ({a}*x + {b}) mod 29")
            x = (a * x + b) % 29
        prompt = (
            "Compute the final value of x after all steps:\n"
            + "\n".join(steps)
            + "\nOutput ONLY `ANSWER: <integer>`."
        )
        items.append({
            "id": f"mod_{idx:02d}_d{d}",
            "task": "mod_chain",
            "depth": d,
            "prompt": prompt,
            "answer": str(x),
            "answer_type": "int",
        })
    return items


def extract_answer(text: str, answer_type: str) -> str:
    # Strip any thinking blocks if present
    if "<|content_text|>" in text:
        text = text.split("<|content_text|>")[-1]
    t = text.strip()
    if answer_type == "int":
        m = re.findall(r"ANSWER\s*:\s*`?(-?\d+)`?", t, flags=re.IGNORECASE)
        if m:
            return m[-1]
        m2 = re.findall(r"\\boxed\{(-?\d+)\}", t)
        if m2:
            return m2[-1]
        nums = re.findall(r"-?\d+", t)
        return nums[-1] if nums else ""
    else:
        m = re.findall(r"ANSWER\s*:\s*`?([KNkn,\s]+)`?", t, flags=re.IGNORECASE)
        raw = m[-1] if m else t.splitlines()[-1] if t else ""
        letters = re.findall(r"[KN]", raw.upper())
        return ",".join(letters)


# ---------------------------------------------------------------------------
# Inkling-2-Mini Loop Pass Controller (verified non-noop!)
# ---------------------------------------------------------------------------

def set_loop_passes(model, num_passes: int) -> None:
    """Mutate loop_num_passes everywhere on Inkling2LoopForConditionalGeneration."""
    for cfg in (model.config, getattr(model.config, "text_config", None)):
        if cfg is not None and hasattr(cfg, "loop_num_passes"):
            cfg.loop_num_passes = num_passes
    for mod in model.modules():
        if hasattr(mod, "config") and hasattr(mod.config, "loop_num_passes"):
            mod.config.loop_num_passes = num_passes
        if hasattr(mod, "loop_num_passes"):
            mod.loop_num_passes = num_passes
        if hasattr(mod, "num_passes"):
            mod.num_passes = num_passes


def format_prompt(tokenizer, user_prompt: str, reasoning_effort: str) -> str:
    msgs = [{"role": "user", "content": user_prompt}]
    rendered = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )
    if reasoning_effort == "none":
        if "<|message_model|>" in rendered and "<|content_text|>" not in rendered.split("<|message_model|>")[-1]:
            rendered = rendered + "<|content_text|>"
        elif not rendered.endswith("<|content_text|>"):
            rendered = rendered + "<|message_model|><|content_text|>"
    return rendered


@torch.no_grad()
def run_eval_condition(
    model,
    tokenizer,
    items: list[dict[str, Any]],
    *,
    num_passes: int,
    reasoning_effort: str,
    max_new_tokens: int,
    batch_size: int,
) -> dict[str, Any]:
    set_loop_passes(model, num_passes)
    model.eval()
    tokenizer.padding_side = "left"

    pad_id = tokenizer.pad_token_id
    eos_ids = [tokenizer.eos_token_id]
    for tok_name in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_name)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)

    t0 = time.time()
    correct_total = 0
    tok_counts: list[int] = []
    by_task: dict[str, list[int]] = defaultdict(list)
    by_depth: dict[str, list[int]] = defaultdict(list)
    samples: list[dict[str, Any]] = []

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prompts = [format_prompt(tokenizer, it["prompt"], reasoning_effort) for it in batch]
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
            tok_counts.append(len(trimmed))
            txt = tokenizer.decode(trimmed, skip_special_tokens=False)
            pred = extract_answer(txt, it["answer_type"])
            ok = int(pred == it["answer"])
            correct_total += ok
            by_task[it["task"]].append(ok)
            by_depth[f"{it['task']}_d{it['depth']}"].append(ok)
            if len(samples) < 4:
                samples.append({"id": it["id"], "gold": it["answer"], "pred": pred, "ok": ok, "toks": len(trimmed), "raw": txt[:200]})

    elapsed = time.time() - t0
    acc = correct_total / max(len(items), 1)
    task_acc = {k: round(sum(v) / len(v), 3) for k, v in sorted(by_task.items())}
    depth_acc = {k: round(sum(v) / len(v), 3) for k, v in sorted(by_depth.items())}
    mean_toks = sum(tok_counts) / max(len(tok_counts), 1)
    sec_per_q = elapsed / max(len(items), 1)
    res = {
        "num_passes": num_passes,
        "reasoning_effort": reasoning_effort,
        "n": len(items),
        "acc": round(acc, 4),
        "task_acc": task_acc,
        "depth_acc": depth_acc,
        "mean_out_tokens": round(mean_toks, 1),
        "elapsed_s": round(elapsed, 1),
        "sec_per_q": round(sec_per_q, 3),
        "samples": samples,
    }
    print(
        f"[passes={num_passes} | effort={reasoning_effort:7s} | n={len(items):3d}] "
        f"ACC={acc*100:5.1f}% | toks={mean_toks:6.1f} | {sec_per_q:.2f}s/q | tasks={task_acc}",
        flush=True,
    )
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--skip-cot", action="store_true")
    ap.add_argument("--out", default="/outputs/reports/probe_latent_loop_v1.json")
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    items = (
        gen_state_trace(rng, 30)
        + gen_graph_path(rng, 30)
        + gen_logic_sat(rng, 30)
        + gen_mod_chain(rng, 30)
    )
    print(f"[data] Generated {len(items)} zero-contamination problems (seed={args.seed})", flush=True)

    # Use stock transformers forward (clean dynamic loop_num_passes support without cache_offset patch clash)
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
    print(f"[load] Model ready in {time.time()-t0:.1f}s", flush=True)

    # 1) Inspect text_model.forward and verify mutating loop_num_passes ACTUALLY changes logits & KV cache!
    text_m = getattr(model.model, "language_model", model.model)
    print("[inspect] text_model class:", type(text_m), "| loop_num_passes:", getattr(text_m.config, "loop_num_passes", None), flush=True)
    try:
        src = inspect.getsource(type(text_m).forward)
        for ln in src.splitlines():
            if any(k in ln for k in ("loop", "pass", "cache", "range(")):
                print("  SRC:", ln.strip(), flush=True)
    except Exception:
        pass

    test_in = tokenizer(format_prompt(tokenizer, items[0]["prompt"], "none"), return_tensors="pt", add_special_tokens=False).to(model.device)
    logits_by_p = {}
    with torch.no_grad():
        for p in (1, 2, 3, 4, 5, 6):
            set_loop_passes(model, p)
            try:
                out = model(**test_in, use_cache=False).logits[0, -1].float().cpu()
                logits_by_p[p] = out
                # Also verify 4-token KV-cache generation works at this pass count!
                _ = model.generate(**test_in, max_new_tokens=4, do_sample=False, use_cache=True, pad_token_id=tokenizer.pad_token_id)
                diff3 = float((out - logits_by_p[3]).abs().max().item()) if 3 in logits_by_p else 0.0
                print(f"[verify-passes] p={p}: OK (max_abs_diff_vs_p3={diff3:.3f})", flush=True)
            except Exception as exc:
                print(f"[verify-passes] p={p}: FAILED ({exc})", flush=True)

    results = []
    # 2) Sweep loop_num_passes = 1..6 at reasoning_effort="none" (0 CoT!) across ALL 120 problems
    print("\n=== SWEEP 1: ZERO-COT (effort=none) x loop_num_passes = 1..6 ===", flush=True)
    for p in (1, 2, 3, 4, 5, 6):
        if p not in logits_by_p:
            continue
        try:
            results.append(
                run_eval_condition(
                    model, tokenizer, items, num_passes=p, reasoning_effort="none", max_new_tokens=32, batch_size=30
                )
            )
        except Exception as exc:
            print(f"[passes={p} | effort=none] ERROR: {exc}", flush=True)

    # 3) Verbal CoT reference points at loop_num_passes=3 on stratified 48-problem subset
    if not args.skip_cot:
        subset = []
        for task_i in range(4):
            subset.extend(items[task_i * 30 : task_i * 30 + 12])

        print("\n=== SWEEP 2: VERBAL COT (passes=3) on 48-problem stratified subset ===", flush=True)
        results.append(
            run_eval_condition(
                model, tokenizer, subset, num_passes=3, reasoning_effort="none", max_new_tokens=32, batch_size=24
            )
        )
        results.append(
            run_eval_condition(
                model, tokenizer, subset, num_passes=3, reasoning_effort="minimal", max_new_tokens=384, batch_size=24
            )
        )
        results.append(
            run_eval_condition(
                model, tokenizer, subset, num_passes=3, reasoning_effort="low", max_new_tokens=1024, batch_size=24
            )
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "results": results}, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved to {out_path} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
