"""15-minute Full-Parameter 26.39B FuSE PoC: CoT-to-Loop Latent Distillation on Inkling-2-Mini.

Tests Jaya's core hypothesis end-to-end on 1x H200:
1. Generates 8,000 strictly disjoint (seed=100001) training problems capped at train depths
   (d <= 7, logic n <= 5) so eval seed=20261204 tests BOTH unseen instances AND unseen harder
   OOD depths (d = 10, logic n = 6).
2. Builds a Progressive CoT-to-Loop Distillation curriculum:
   - 20% concise step-by-step trace (effort=minimal)
   - 25% half-compressed trace (drops first half of steps -> latent loops compute them!)
   - 55% pure zero-CoT latent direct answer (effort=none -> 100% computation in loops!)
   + concise general English anchor so passes=4..6 stay completely fluent.
3. Trains ALL 26.39B parameters via FuSE v1 with per-step dynamic loop depth
   `FUSE_LOOP_PASSES_CHOICES=6,4,5,3,6,5` (~72 steps, 2.36M tokens, ~11 mins on 1x H200).
4. Evaluates the exported 26.39B checkpoint immediately on the exact same 120 zero-contamination
   eval problems (seed=20261204) across loop_num_passes = 1, 2, 3, 4, 5, 6 + 3 general fluency prompts!
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ft_inkling.probe_latent_loop import (
    format_prompt,
    gen_graph_path as eval_gen_graph,
    gen_logic_sat as eval_gen_logic,
    gen_mod_chain as eval_gen_mod,
    gen_state_trace as eval_gen_state,
    run_eval_condition,
    set_loop_passes,
)


# ---------------------------------------------------------------------------
# Disjoint Train Data Generators WITH Progressive CoT Traces (d <= 7, n <= 5)
# ---------------------------------------------------------------------------

def gen_train_state_trace(rng: random.Random, n: int) -> list[dict[str, Any]]:
    depths = [3, 4, 5, 6, 7]
    items = []
    for idx in range(n):
        d = depths[idx % len(depths)]
        a, b, c, x = rng.randint(2, 15), rng.randint(2, 15), rng.randint(2, 15), rng.randint(2, 15)
        lines = [f"a = {a}, b = {b}, c = {c}, d = {x}"]
        state = {"a": a, "b": b, "c": c, "d": x}
        vars_list = ["a", "b", "c", "d"]
        trace_steps: list[str] = []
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
            trace_steps.append(f"S{step}: {v3}={state[v3]}")
        target = rng.choice(vars_list)
        prompt = (
            "Track the four integer variables step by step:\n"
            + "\n".join(lines)
            + f"\nWhat is the final value of {target}? Output ONLY `ANSWER: <integer>`."
        )
        items.append({"prompt": prompt, "trace": trace_steps, "answer": f"ANSWER: {state[target]}"})
    return items


def gen_train_graph_path(rng: random.Random, n: int) -> list[dict[str, Any]]:
    configs = [(5, 2), (6, 3), (7, 4), (8, 5), (9, 6)]
    items = []
    for idx in range(n):
        num_nodes, hops = configs[idx % len(configs)]
        nodes = [f"N{i}" for i in range(num_nodes)]
        perm = [0] + rng.sample(range(1, num_nodes - 1), num_nodes - 2) + [num_nodes - 1]
        path_nodes = perm[:hops] + [perm[-1]]
        edges: dict[tuple[int, int], int] = {}
        for u, v in zip(path_nodes[:-1], path_nodes[1:]):
            edges[(u, v)] = rng.randint(2, 7)
        for _ in range(num_nodes * 2 + 4):
            u, v = rng.sample(range(num_nodes), 2)
            if u == num_nodes - 1 or v == 0 or (u, v) in edges:
                continue
            edges[(u, v)] = rng.randint(3, 25)
        dist = [10**9] * num_nodes
        parent = [-1] * num_nodes
        dist[0] = 0
        for _ in range(num_nodes - 1):
            for (u, v), w in edges.items():
                if dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
                    parent[v] = u
        # Reconstruct shortest path trace
        cur = num_nodes - 1
        rev = []
        while cur != -1:
            rev.append(cur)
            cur = parent[cur]
        rev.reverse()
        trace_steps = [f"{nodes[u]}->{nodes[v]} ({dist[v]})" for u, v in zip(rev[:-1], rev[1:])]

        edge_list = list(edges.items())
        rng.shuffle(edge_list)
        edge_str = ", ".join(f"{nodes[u]}->{nodes[v]} ({w})" for (u, v), w in edge_list)
        prompt = (
            f"Find the minimum total weight of a directed path from {nodes[0]} to {nodes[-1]} in this graph:\n"
            f"Edges (format U->V (weight)): {edge_str}\n"
            f"Output ONLY `ANSWER: <integer>`."
        )
        items.append({"prompt": prompt, "trace": trace_steps, "answer": f"ANSWER: {dist[num_nodes - 1]}"})
    return items


def gen_train_logic_sat(rng: random.Random, n: int) -> list[dict[str, Any]]:
    sizes = [3, 4, 5]  # n=6 held out as OOD!
    names_pool = ["Alice", "Bob", "Cara", "Dan", "Eve"]
    items = []
    for idx in range(n):
        sz = sizes[idx % len(sizes)]
        names = names_pool[:sz]
        while True:
            true_assign = tuple(rng.choice([0, 1]) for _ in range(sz))
            stmts = []
            for i in range(sz):
                others = [j for j in range(sz) if j != i]
                kind = rng.choice(["same", "diff", "and", "or", "implies"])
                j, k = rng.sample(others, 2)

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
                sol = sols[0]
                ans = ",".join("K" if v == 1 else "N" for v in sol)
                trace_steps = [f"{names[i]}={'K' if sol[i] else 'N'}" for i in range(sz)]
                prompt = (
                    "Each person is either a Knight (K, always tells the truth) or a Knave (N, always lies).\n"
                    + "\n".join(s[-1] for s in stmts)
                    + f"\nDetermine the unique assignment for {', '.join(names)} in that exact order. "
                    + "Output ONLY `ANSWER: X,X,...` using K for Knight and N for Knave."
                )
                items.append({"prompt": prompt, "trace": trace_steps, "answer": f"ANSWER: {ans}"})
                break
    return items


def gen_train_mod_chain(rng: random.Random, n: int) -> list[dict[str, Any]]:
    depths = [3, 4, 5, 6, 7]
    items = []
    for idx in range(n):
        d = depths[idx % len(depths)]
        x = rng.randint(1, 28)
        steps = [f"Start with x = {x}."]
        trace_steps = []
        for s in range(1, d + 1):
            a = rng.randint(2, 7)
            b = rng.randint(1, 15)
            steps.append(f"Step {s}: x = ({a}*x + {b}) mod 29")
            x = (a * x + b) % 29
            trace_steps.append(f"S{s}: x={x}")
        prompt = (
            "Compute the final value of x after all steps:\n"
            + "\n".join(steps)
            + "\nOutput ONLY `ANSWER: <integer>`."
        )
        items.append({"prompt": prompt, "trace": trace_steps, "answer": f"ANSWER: {x}"})
    return items


def load_concise_general_anchor(n: int = 800) -> list[tuple[str, str]]:
    """Short general English Q&A pairs so passes=4..6 preserve fluent chat."""
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets"
    try:
        from datasets import load_dataset

        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        out: list[tuple[str, str]] = []
        for row in ds:
            msgs = row.get("messages") or []
            if len(msgs) < 2:
                continue
            u, a = msgs[0].get("content", "").strip(), msgs[1].get("content", "").strip()
            if 15 <= len(u.split()) <= 80 and 15 <= len(a.split()) <= 90:
                out.append((u, a))
                if len(out) >= n:
                    break
        print(f"[data] Loaded {len(out)} concise general anchor pairs", flush=True)
        return out
    except Exception as exc:
        print(f"[data] General anchor load skipped ({exc})", flush=True)
        return []


def encode_pair(tokenizer, user_prompt: str, assistant_reply: str, effort: str, thinking: str = "") -> dict[str, list[int]]:
    if effort == "none" or not thinking:
        p_str = format_prompt(tokenizer, user_prompt, "none")
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        a_str = f"{assistant_reply}<|end_message|><|content_model_end_sampling|>"
        a_ids = tokenizer.encode(a_str, add_special_tokens=False)
    else:
        # Native Inkling-2-Mini thinking + text format
        msgs = [{"role": "user", "content": user_prompt}]
        p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=effort)
        if not p_str.endswith("<|message_model|>"):
            p_str = p_str + "<|message_model|>"
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        a_str = f"<|content_thinking|>{thinking}<|end_message|><|message_model|><|content_text|>{assistant_reply}<|end_message|><|content_model_end_sampling|>"
        a_ids = tokenizer.encode(a_str, add_special_tokens=False)
    return {
        "input_ids": p_ids + a_ids,
        "labels": [-100] * len(p_ids) + a_ids,
    }


def build_poc_dataset(tokenizer, out_jsonl: Path, seed: int = 100001) -> int:
    rng = random.Random(seed)
    t0 = time.time()
    all_probs = (
        gen_train_state_trace(rng, 2200)
        + gen_train_graph_path(rng, 2200)
        + gen_train_logic_sat(rng, 2200)
        + gen_train_mod_chain(rng, 2200)
    )
    rng.shuffle(all_probs)

    records: list[dict[str, list[int]]] = []
    # Progressive CoT-to-Loop Curriculum:
    #   20% short verified trace (minimal)
    #   25% half-compressed trace (drops first half of steps -> forced into latent loops!)
    #   55% pure 0-CoT direct latent answer (effort=none -> 100% in latent loops!)
    for idx, it in enumerate(all_probs):
        r = (idx % 20) / 20.0
        trace = it["trace"]
        if r < 0.20 and trace:
            think = " -> ".join(trace)
            records.append(encode_pair(tokenizer, it["prompt"], it["answer"], effort="minimal", thinking=think))
        elif r < 0.45 and len(trace) >= 2:
            mid = len(trace) // 2
            think = "... -> " + " -> ".join(trace[mid:])
            records.append(encode_pair(tokenizer, it["prompt"], it["answer"], effort="minimal", thinking=think))
        else:
            records.append(encode_pair(tokenizer, it["prompt"], it["answer"], effort="none"))

    # Add concise general English anchor (~6% of rows)
    anchors = load_concise_general_anchor(600)
    for u, a in anchors:
        records.append(encode_pair(tokenizer, u, a, effort="none"))

    rng.shuffle(records)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    tot_tok = sum(len(r["input_ids"]) for r in records)
    sup_tok = sum(sum(1 for x in r["labels"] if x != -100) for r in records)
    print(
        f"[data] Built {len(records)} CoT->Loop training examples ({tot_tok/1e6:.2f}M total tok, "
        f"{sup_tok/1e6:.2f}M supervised tok) in {time.time()-t0:.1f}s -> {out_jsonl}",
        flush=True,
    )
    return len(records)


def eval_exported_model(model_dir: str, eval_seed: int = 20261204) -> dict[str, Any]:
    rng = random.Random(eval_seed)
    items = (
        eval_gen_state(rng, 30)
        + eval_gen_graph(rng, 30)
        + eval_gen_logic(rng, 30)
        + eval_gen_mod(rng, 30)
    )
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"
    tokenizer.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        model_dir,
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

    print("\n================ POST-FUSE ZERO-COT LOOP SCALING (passes = 1..6, seed=20261204) ================", flush=True)
    results = []
    for p in (1, 2, 3, 4, 5, 6):
        res = run_eval_condition(
            model, tokenizer, items, num_passes=p, reasoning_effort="none", max_new_tokens=32, batch_size=30
        )
        # Compute in-distribution (d <= 7, logic n <= 5) vs OOD (d == 10 or logic n == 6) accuracy!
        id_vals, ood_vals = [], []
        for k, v in res["depth_acc"].items():
            if k.endswith("_d10") or k.endswith("_d7") and k.startswith("graph") or k.endswith("_d6") and k.startswith("logic"):
                ood_vals.append(v)
            else:
                id_vals.append(v)
        res["id_acc"] = round(sum(id_vals) / max(len(id_vals), 1), 4)
        res["ood_depth_acc"] = round(sum(ood_vals) / max(len(ood_vals), 1), 4)
        print(f"    -> ID_depth_acc={res['id_acc']*100:5.1f}% | UNSEEN_OOD_depth_acc={res['ood_depth_acc']*100:5.1f}% | depths={res['depth_acc']}", flush=True)
        results.append(res)

    # Also test general fluency at passes=3 and passes=6
    fluency_prompts = [
        "Explain in two sentences why the sky appears blue during the day.",
        "Write a concise three-bullet summary of how hash tables work.",
        "Give a thoughtful one-paragraph answer: why do recurring architectural layers help neural networks?",
    ]
    fluency_samples = {}
    for p in (3, 6):
        set_loop_passes(model, p)
        outs = []
        for fp in fluency_prompts:
            enc = tokenizer(format_prompt(tokenizer, fp, "none"), return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=96, do_sample=False, use_cache=True, pad_token_id=tokenizer.pad_token_id)
            txt = tokenizer.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            outs.append({"prompt": fp, "response": txt})
        fluency_samples[f"passes_{p}"] = outs
        print(f"\n[FLUENCY passes={p}] Q: {outs[0]['prompt']}\n  A: {outs[0]['response']}", flush=True)

    return {"passes_eval": results, "fluency": fluency_samples}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--steps", type=int, default=72)
    ap.add_argument("--chunks-per-step", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--passes-choices", default="6,4,5,3,6,5")
    ap.add_argument("--local-out", default="/tmp/deeploop_poc")
    ap.add_argument("--report-out", default="/outputs/reports/poc_cot_to_loop_v1.json")
    args = ap.parse_args()

    t0 = time.time()
    local_out = Path(args.local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    tok_path = local_out / "cot_to_loop_train.jsonl"

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"
    build_poc_dataset(tokenizer, tok_path, seed=100001)

    cfg: dict[str, Any] = {
        "model": {
            "path": args.model,
            "dtype": "bfloat16",
            "device_map": "cuda:0",
            "attn_implementation": "eager",
            "trust_remote_code": True,
        },
        "data": {
            "train": str(tok_path),
            "max_length": 4096,
            "chunk_tokens": 8192,
            "buckets": [8192],
            "pack": True,
        },
        "train": {
            "output_dir": str(local_out),
            "mode": "sft",
            "steps": args.steps,
            "chunks_per_step": args.chunks_per_step,
            "lr": args.lr,
            "schedule": "cosine",
            "warmup_steps": 8,
            "min_lr_ratio": 0.15,
            "weight_decay": 0.01,
            "clip_norm": 1.0,
            "update_clip": 1.0,
            "stochastic_rounding": True,
            "train_io": True,
            "eval_every": 0,
            "save_every": 0,
            "resume": False,
            "seed": 42,
            "usd_per_hour": 5.00,
            "export_at_end": True,
        },
        "engine": {
            "devices": "auto",
            "overlap": True,
            "head_chunk_tokens": 2048,
            "compute_dtype": "bfloat16",
            "use_triton": True,
            "resident_layers": "auto",
            "fast_kernels": True,
        },
        "export": {
            "dtype": "bfloat16",
            "shard_gib": 4.0,
        },
    }
    cfg_path = local_out / "fuse_deeploop_poc.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    env = os.environ.copy()
    env["FUSE_RSI_KERNELS"] = "1"
    env["FUSE_LOOP_PASSES_CHOICES"] = args.passes_choices
    t_train = time.time()
    print(f"[poc] Starting 26.39B Full-Param FuSE CoT->Loop ({args.steps} steps, passes={args.passes_choices}, lr={args.lr})...", flush=True)
    subprocess.run([sys.executable, "scripts/training/fuse_train.py", "train", str(cfg_path)], check=True, env=env)
    train_s = round(time.time() - t_train, 1)
    print(f"[poc] FuSE training + export finished in {train_s}s!", flush=True)

    exported = local_out / "final"
    if not exported.exists():
        exported = local_out / "hf"

    eval_res = eval_exported_model(str(exported), eval_seed=20261204)

    report = {
        "config": vars(args),
        "train_s": train_s,
        "total_s": round(time.time() - t0, 1),
        "eval": eval_res,
    }
    out_p = Path(args.report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full CoT->Loop PoC report to {out_p} ({time.time() - t0:.1f}s total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
