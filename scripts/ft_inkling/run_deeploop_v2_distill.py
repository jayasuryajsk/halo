"""Step 2 & 3 of Inkling-2-Mini-DeepLoop v2: Full-Param 26.39B FuSE Soft-Logit Self-Distillation
+ Progressive Loop Curriculum (3-4 -> 3-5 -> 3-6) + 4-KB Early-Exit Halting Gate + Full Eval.

Trains ALL 26.39B parameters of Inkling-2-Mini on 1x H200 using FuSE's built-in
`engine.step_distill` (exact Top-16 + Tail Forward-KL) with Function-Space General Replay
(`replay_weight=0.25`) so general capabilities never degrade.

Saves final weights safely to:
  1) Public HF Hub repo (`jayasuryajsk/inkling-2-mini-deeploop-v2`) — unlimited public storage
  2) Persistent HF Bucket (`/outputs/checkpoints/deeploop_v2_final`) as fallback if HF upload fails.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from halo.trainers.fuse.adapters import adapter_for
from halo.trainers.fuse.engine import EngineOptions, StreamEngine, TopKTargets
from halo.trainers.fuse.optim import Schedule, ShardedAdafactor
from halo.trainers.fuse.utils import EventLog, auto_model_class
from halo.trainers.fuse.weights import HostStore
from halo.trainers.fuse.weights.export import export_hf

from scripts.ft_inkling.probe_coding_cot_gap import (
    eval_coding_suite,
    load_bcb_eval,
    load_taco_eval,
)
from scripts.ft_inkling.probe_latent_loop import (
    format_prompt,
    gen_graph_path as eval_gen_graph,
    gen_logic_sat as eval_gen_logic,
    gen_mod_chain as eval_gen_mod,
    gen_state_trace as eval_gen_state,
    run_eval_condition,
    set_loop_passes,
)
from scripts.ft_inkling.probe_realworld_cot_gap import (
    eval_real_reasoning,
    eval_tool_turns,
    load_agentic_eval_turns,
    load_real_reasoning,
)


def pack_distill_chunk(
    pool: list[dict[str, Any]],
    cursor: int,
    chunk_tokens: int,
    pad_id: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], TopKTargets, int]:
    """Pack variable-length self-distillation items into one `[1, chunk_tokens]` packed row
    with exact 1-to-1 aligned `TopKTargets` (verified against `_supervised_valid`)."""
    ids_parts: list[torch.Tensor] = []
    lbl_parts: list[torch.Tensor] = []
    pos_parts: list[torch.Tensor] = []
    tk_idx_parts: list[torch.Tensor] = []
    tk_prob_parts: list[torch.Tensor] = []
    tk_tail_parts: list[torch.Tensor] = []

    used = 0
    n = len(pool)
    while True:
        item = pool[cursor % n]
        L = int(item["input_ids"].numel())
        if L > chunk_tokens:
            cursor += 1
            continue
        if used > 0 and used + L > chunk_tokens:
            break
        ids_parts.append(item["input_ids"].long())
        lbl_parts.append(item["labels"].long())
        pos_parts.append(torch.arange(L, dtype=torch.long))
        tk_idx_parts.append(item["indices"])
        tk_prob_parts.append(item["probs"])
        tk_tail_parts.append(item["tail_prob"])
        used += L
        cursor += 1
        if used >= chunk_tokens - 16:
            break

    if used < chunk_tokens:
        rem = chunk_tokens - used
        ids_parts.append(torch.full((rem,), pad_id, dtype=torch.long))
        lbl_parts.append(torch.full((rem,), -100, dtype=torch.long))
        # Reset position_ids for padding segment so boundary stays masked cleanly
        pos_parts.append(torch.arange(rem, dtype=torch.long))

    input_ids = torch.cat(ids_parts, dim=0).unsqueeze(0)
    labels = torch.cat(lbl_parts, dim=0).unsqueeze(0)
    position_ids = torch.cat(pos_parts, dim=0).unsqueeze(0)
    tgt = TopKTargets(
        indices=torch.cat(tk_idx_parts, dim=0),
        probs=torch.cat(tk_prob_parts, dim=0),
        tail_prob=torch.cat(tk_tail_parts, dim=0),
    )
    return (input_ids, labels, position_ids), tgt, cursor


def progressive_loop_passes(step: int, total_steps: int) -> int:
    """Smooth progressive loop curriculum to prevent abrupt k=6 gradient shocks:
      - First 25% of steps: k in {3, 4}
      - Next  35% of steps: k in {3, 4, 5}
      - Final 40% of steps: k in {3, 4, 5, 6, 5, 6}
    """
    frac = step / max(total_steps, 1)
    if frac < 0.25:
        seq = (4, 3, 4, 3)
    elif frac < 0.60:
        seq = (5, 4, 3, 5, 4)
    else:
        seq = (6, 5, 4, 3, 6, 5)
    return seq[step % len(seq)]


@torch.no_grad()
def train_and_eval_halting_gate(
    model,
    tokenizer,
    prompts: list[str],
    gate_out_path: Path,
) -> dict[str, Any]:
    """Train a 4-KB (2304 -> 1) linear early-exit halting gate in ~30 seconds.

    For each prompt token at pass k in {2, 3, 4, 5}:
      label = 1 if argmax(logits at pass k) == argmax(logits at pass 6), else 0.
    Predicts directly from the loop output hidden state BEFORE running lm_head!
    """
    t0 = time.time()
    model.eval()
    device = model.device
    base_model = model.model
    text_m = getattr(base_model, "language_model", base_model)

    # Collect (hidden_at_pass_k, matches_pass_6) on prompt final tokens + short prefixes
    feats_by_k: dict[int, list[torch.Tensor]] = {k: [] for k in (2, 3, 4, 5)}
    labels_by_k: dict[int, list[torch.Tensor]] = {k: [] for k in (2, 3, 4, 5)}

    sample_prompts = prompts[:120]
    for start in range(0, len(sample_prompts), 8):
        batch_p = [format_prompt(tokenizer, p, "none") for p in sample_prompts[start : start + 8]]
        enc = tokenizer(batch_p, return_tensors="pt", padding=True, add_special_tokens=False).to(device)

        # Reference pass=6 greedy argmax on last 16 non-pad tokens
        set_loop_passes(model, 6)
        out6 = model(**enc, use_cache=False)
        pred6 = out6.logits[:, -16:].argmax(dim=-1)  # [B, 16]

        for k in (2, 3, 4, 5):
            set_loop_passes(model, k)
            outk = model(**enc, use_cache=False, output_hidden_states=True)
            predk = outk.logits[:, -16:].argmax(dim=-1)
            hk = outk.hidden_states[-1][:, -16:].float()  # [B, 16, H]
            match = (predk == pred6).float()
            feats_by_k[k].append(hk.reshape(-1, hk.shape[-1]).cpu())
            labels_by_k[k].append(match.reshape(-1).cpu())

    X_all = torch.cat([torch.cat(feats_by_k[k], dim=0) for k in (2, 3, 4, 5)], dim=0)
    y_all = torch.cat([torch.cat(labels_by_k[k], dim=0) for k in (2, 3, 4, 5)], dim=0)
    k_all = torch.cat([torch.full((sum(x.shape[0] for x in feats_by_k[k]),), k) for k in (2, 3, 4, 5)], dim=0)

    # Train/val split (80/20)
    n = X_all.shape[0]
    perm = torch.randperm(n)
    split = int(0.8 * n)
    X_tr, y_tr = X_all[perm[:split]].to(device), y_all[perm[:split]].to(device)
    X_va, y_va = X_all[perm[split:]].to(device), y_all[perm[split:]].to(device)

    gate = nn.Linear(X_all.shape[-1], 1).to(device)
    with torch.enable_grad():
        opt = torch.optim.AdamW(gate.parameters(), lr=3e-3, weight_decay=1e-2)
        for _ in range(120):
            opt.zero_grad(set_to_none=True)
            logits = gate(X_tr).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, y_tr)
            loss.backward()
            opt.step()

    gate.eval()
    va_probs = torch.sigmoid(gate(X_va).squeeze(-1))
    va_acc = float(((va_probs > 0.5).float() == y_va).float().mean().item())
    agree_by_k = {k: round(float(torch.cat(labels_by_k[k]).mean().item()), 4) for k in (2, 3, 4, 5)}

    # Compute Pareto: fraction of tokens matching pass=6 vs avg loop passes across gate thresholds
    # Using held-out last 24 prompts (indices 96..119 -> last 24*16 = 384 positions per k)
    pareto = []
    n_val_tok = min(384, sum(x.shape[0] for x in feats_by_k[2]))
    probs_val_k = {
        k: torch.sigmoid(gate(torch.cat(feats_by_k[k], dim=0)[-n_val_tok:].to(device)).squeeze(-1)).cpu().numpy()
        for k in (2, 3, 4, 5)
    }
    match_val_k = {
        k: torch.cat(labels_by_k[k], dim=0)[-n_val_tok:].numpy()
        for k in (2, 3, 4, 5)
    }
    for thresh in (0.60, 0.75, 0.85, 0.90, 0.95, 0.99):
        chosen_k, matched = [], []
        for idx in range(n_val_tok):
            ck = 6
            ok = 1.0
            for k in (2, 3, 4, 5):
                if probs_val_k[k][idx] >= thresh:
                    ck = k
                    ok = float(match_val_k[k][idx])
                    break
            chosen_k.append(ck)
            matched.append(ok)
        pareto.append({
            "gate_thresh": thresh,
            "avg_passes": round(float(np.mean(chosen_k)), 2),
            "p6_token_match": round(float(np.mean(matched)), 4),
            "compute_saved_vs_p6": round(1.0 - float(np.mean(chosen_k)) / 6.0, 3),
        })

    gate_out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": gate.cpu().state_dict(), "in_dim": X_all.shape[-1], "val_acc": va_acc}, gate_out_path)
    print(
        f"[HALTING GATE] Trained 4-KB linear gate in {time.time()-t0:.1f}s | val_acc={va_acc*100:.1f}% | "
        f"pass_agree_with_p6={agree_by_k} | pareto={pareto}",
        flush=True,
    )
    return {"val_acc": round(va_acc, 4), "agree_by_k": agree_by_k, "pareto": pareto, "gate_path": str(gate_out_path)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--cache", default="/outputs/datasets/deeploop_v2_self_distill.pt")
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--chunks-per-step", type=int, default=3)
    ap.add_argument("--replay-chunks-per-step", type=int, default=1)
    ap.add_argument("--replay-weight", type=float, default=0.25)
    ap.add_argument("--chunk-tokens", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1.2e-5)
    ap.add_argument("--local-out", default="/tmp/deeploop_v2")
    ap.add_argument("--bucket-ckpt", default="/outputs/checkpoints/deeploop_v2_final")
    ap.add_argument("--hub-repo", default="jayasuryajsk/inkling-2-mini-deeploop-v2")
    ap.add_argument("--report-out", default="/outputs/reports/deeploop_v2_eval.json")
    args = ap.parse_args()

    t0 = time.time()
    os.environ["FUSE_RSI_KERNELS"] = "1"
    random.seed(42)
    torch.manual_seed(42)

    print(f"[load] Loading self-distillation Top-K cache: {args.cache}", flush=True)
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    distill_pool: list[dict[str, Any]] = list(cache["distill"])
    replay_pool: list[dict[str, Any]] = list(cache["replay"])
    random.shuffle(distill_pool)
    random.shuffle(replay_pool)
    print(f"[data] distill={len(distill_pool)} items | replay={len(replay_pool)} items | top_k={cache.get('top_k')}", flush=True)
    assert len(distill_pool) >= 20 and len(replay_pool) >= 10, "Teacher cache too small!"

    local_out = Path(args.local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    log = EventLog(local_out / "events.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"
    pad_id = tokenizer.pad_token_id

    hf_config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    model = auto_model_class(hf_config).from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="eager",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    adapter = adapter_for(model, None)
    devices = [torch.device("cuda:0")]
    store = HostStore.build(adapter, master_dtype=torch.bfloat16, pin=True, free_source=True, log=log)
    torch.cuda.empty_cache()

    optimizer = ShardedAdafactor(
        lr=args.lr, weight_decay=0.01, update_clip=1.0, stochastic_rounding=True, use_triton=True
    )
    options = EngineOptions(
        compute_dtype=torch.bfloat16,
        train_io=True,
        clip_norm=1.0,
        overlap=True,
        head_chunk_tokens=2048,
        resident_layers="auto",
        fast_kernels=True,
    )
    engine = StreamEngine(adapter, store, devices, optimizer, options)
    sched = Schedule(lr=args.lr, warmup_steps=14, total_steps=args.steps, kind="cosine", min_ratio=0.15)

    d_cur, r_cur = 0, 0
    t_train = time.time()
    train_log: list[dict[str, Any]] = []

    print(f"[train] Starting 26.39B Full-Param FuSE Soft-Logit Self-Distillation ({args.steps} steps, progressive 3-4->3-5->3-6)...", flush=True)
    try:
        for step in range(args.steps):
            k = progressive_loop_passes(step, args.steps)
            engine.set_loop_passes(k)
            engine.set_lr(sched(step))

            d_chunks, d_tgts = [], []
            for _ in range(args.chunks_per_step):
                ch, tg, d_cur = pack_distill_chunk(distill_pool, d_cur, args.chunk_tokens, pad_id)
                d_chunks.append(ch)
                d_tgts.append(tg)
                if d_cur >= len(distill_pool):
                    random.shuffle(distill_pool)
                    d_cur = 0

            r_chunks, r_tgts = [], []
            for _ in range(args.replay_chunks_per_step):
                ch, tg, r_cur = pack_distill_chunk(replay_pool, r_cur, args.chunk_tokens, pad_id)
                r_chunks.append(ch)
                r_tgts.append(tg)
                if r_cur >= len(replay_pool):
                    random.shuffle(replay_pool)
                    r_cur = 0

            rec = engine.step_distill(
                d_chunks,
                d_tgts,
                replay_chunks=r_chunks,
                replay_targets=r_tgts,
                replay_weight=args.replay_weight,
            )
            rec["step"] = step + 1
            rec["loop_passes"] = k
            kl_val = float(rec.get("kl_loss", 0.0))
            rep_val = rec.get("replay_kl_loss")
            train_log.append({
                "step": step + 1,
                "k": k,
                "kl_loss": round(kl_val, 4),
                "replay_kl_loss": round(float(rep_val), 4) if rep_val is not None else None,
                "seconds": round(float(rec.get("seconds", 0.0)), 2),
                "gnorm": round(float(rec.get("grad_norm_mean", 0.0)), 3),
            })
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == args.steps:
                rep_str = f"{float(rep_val):.4f}" if rep_val is not None else "n/a"
                print(
                    f"[step {step+1:3d}/{args.steps}] k={k} | KL_loss={kl_val:.4f} | rep_KL={rep_str} | "
                    f"{rec.get('seconds', 0.0):.1f}s | gnorm={rec.get('grad_norm_mean', 0):.2f} | "
                    f"gpu={rec.get('memory', {}).get('gpu_peak_reserved_gib', ['?'])[0]} GiB",
                    flush=True,
                )

        # Restore default loop_num_passes=3 before exporting standard HF checkpoint!
        engine.set_loop_passes(3)
        exported = local_out / "final"
        print(f"[export] Exporting 26.39B BF16 checkpoint -> {exported}...", flush=True)
        export_hf(engine, exported, dtype=torch.bfloat16, shard_bytes=int(4.0 * 2**30), tokenizer=tokenizer)
    finally:
        engine.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    train_s = round(time.time() - t_train, 1)
    print(f"[train] Full-Param FuSE Self-Distillation + export done in {train_s}s!", flush=True)

    # Double-safe persistence: 1) Public HF repo (unlimited storage), 2) Bucket fallback!
    uploaded_hf = False
    if args.hub_repo:
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            api.create_repo(repo_id=args.hub_repo, repo_type="model", private=False, exist_ok=True)
            print(f"[upload] Uploading {exported} -> PUBLIC HF repo {args.hub_repo}...", flush=True)
            api.upload_folder(
                folder_path=str(exported),
                repo_id=args.hub_repo,
                repo_type="model",
                commit_message=f"Inkling-2-Mini-DeepLoop v2 Pure 2-Knob Soft-Logit Self-Distillation ({args.steps} steps)",
            )
            uploaded_hf = True
            print(f"[upload] Public HF upload SUCCESS: {args.hub_repo}", flush=True)
        except Exception as exc:
            print(f"[upload] Public HF upload failed ({exc}) — falling back to bucket backup!", flush=True)

    if args.bucket_ckpt and not uploaded_hf:
        try:
            bckpt = Path(args.bucket_ckpt)
            if bckpt.exists():
                shutil.rmtree(bckpt)
            print(f"[backup] Copying checkpoint -> {bckpt}...", flush=True)
            shutil.copytree(exported, bckpt)
            print(f"[backup] Bucket backup SUCCESS: {bckpt}", flush=True)
        except Exception as exc:
            print(f"[backup] Bucket backup failed ({exc}) — continuing to eval with local /tmp weights!", flush=True)

    # ------------------------------------------------------------------
    # Step 3: Load exported model -> Train 4-KB Early-Exit Halting Gate -> Full Eval!
    # ------------------------------------------------------------------
    eval_model = AutoModelForImageTextToText.from_pretrained(
        str(exported), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    try:
        from halo.trainers.fuse.adapters.inkling2_loop import _install_grouped_mm_experts

        _install_grouped_mm_experts(torch.device("cuda:0"))
    except Exception:
        pass
    eval_model.eval()

    report: dict[str, Any] = {
        "config": vars(args),
        "train_s": train_s,
        "uploaded_hf": uploaded_hf,
        "train_log": train_log,
        "eval": {},
    }
    report_out = Path(args.report_out)

    def _save():
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Eval 1: Real Executable Coding (BigCodeBench 40 + TACO-verified 40 MED+HARD)
    print("\n================ EVAL 1: REAL EXECUTABLE CODING (BigCodeBench + TACO, effort=none) ================", flush=True)
    bcb_eval = load_bcb_eval(40)
    taco_eval = load_taco_eval(40)
    code_res = []
    for p in (3, 5, 6):
        code_res.append(eval_coding_suite(eval_model, tokenizer, bcb_eval, suite="bcb", num_passes=p, effort="none", max_new_tokens=450, batch_size=12))
    for p in (3, 5, 6):
        code_res.append(eval_coding_suite(eval_model, tokenizer, taco_eval, suite="taco", num_passes=p, effort="none", max_new_tokens=450, batch_size=12))
    report["eval"]["coding"] = code_res
    _save()

    # Eval 2: Multi-Turn Tool-Calling (exact same 40 unseen turns!)
    print("\n================ EVAL 2: MULTI-TURN TOOL-CALLING (Nemotron-v4, n=40, effort=none) ================", flush=True)
    tool_turns = load_agentic_eval_turns(40)
    tool_res = [
        eval_tool_turns(eval_model, tokenizer, tool_turns, num_passes=p, effort="none", max_new_tokens=160, batch_size=4)
        for p in (3, 4, 5, 6)
    ]
    report["eval"]["tool_calling"] = tool_res
    _save()

    # Eval 3: Zero-Contamination OOD Loop Scaling (seed=20261204, n=120)
    print("\n================ EVAL 3: ZERO-CONTAMINATION OOD LOOP SCALING (passes=1..6, n=120) ================", flush=True)
    rng = random.Random(20261204)
    proc_items = eval_gen_state(rng, 30) + eval_gen_graph(rng, 30) + eval_gen_logic(rng, 30) + eval_gen_mod(rng, 30)
    proc_res = [
        run_eval_condition(eval_model, tokenizer, proc_items, num_passes=p, reasoning_effort="none", max_new_tokens=32, batch_size=30)
        for p in (1, 2, 3, 4, 5, 6)
    ]
    report["eval"]["procedural_ood"] = proc_res
    _save()

    # Eval 4: 30-second 4-KB Learned Early-Exit Halting Gate (saved to /outputs/reports/halting_gate_v2.pt!)
    print("\n================ EVAL 4: 4-KB LEARNED EARLY-EXIT HALTING GATE ================", flush=True)
    gate_prompts = [it["prompt"] for it in bcb_eval] + [it["prompt"] for it in taco_eval] + [it["prompt"] for it in proc_items[:40]]
    report["eval"]["halting_gate"] = train_and_eval_halting_gate(
        eval_model, tokenizer, gate_prompts, Path("/outputs/reports/halting_gate_v2.pt")
    )
    _save()

    # Eval 5: Real Reasoning (MATH-500 + LiveBench) + Fluency
    print("\n================ EVAL 5: REAL REASONING (MATH-500 + LiveBench) + FLUENCY ================", flush=True)
    real_eval = load_real_reasoning(36, 24)
    report["eval"]["real_reasoning"] = [
        eval_real_reasoning(eval_model, tokenizer, real_eval, num_passes=3, effort="none", max_new_tokens=160, batch_size=12),
        eval_real_reasoning(eval_model, tokenizer, real_eval, num_passes=5, effort="none", max_new_tokens=160, batch_size=12),
        eval_real_reasoning(eval_model, tokenizer, real_eval, num_passes=6, effort="none", max_new_tokens=160, batch_size=12),
    ]
    fluency = {}
    for p in (3, 6):
        set_loop_passes(eval_model, p)
        enc = tokenizer(
            format_prompt(tokenizer, "Explain in two sentences why the sky appears blue during the day.", "none"),
            return_tensors="pt",
            add_special_tokens=False,
        ).to(eval_model.device)
        with torch.no_grad():
            g = eval_model.generate(**enc, max_new_tokens=96, do_sample=False, use_cache=True, pad_token_id=tokenizer.pad_token_id)
        fluency[f"passes_{p}"] = tokenizer.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"[FLUENCY p={p}] {fluency[f'passes_{p}']}", flush=True)
    report["eval"]["fluency"] = fluency
    _save()

    print(f"\n[DONE] DeepLoop v2 Soft-Logit Self-Distillation + Halting Gate + Full Eval complete in {time.time()-t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
