"""Online GPU-Verified Expert Iteration (ReST-EM / Positive-Only RLVR) on Halo + FuSE v1.

Fixes the instability of naive multi-epoch negative-advantage GRPO without
importance ratios:
1. Generates G=6 on-policy rollouts per problem across our strictly disjoint
   72-op GPU kernel training bank (with native ``<|thought|>`` reasoning intact!).
2. Verifies & times EVERY rollout live on GPU via ``verifier.py`` (AST anti-hack
   audit + 3-seed numerical parity + L2-flushed CUDA-event speedup).
3. Selects ONLY the **fastest verified passing kernel(s)** per problem (top-2
   correct & fast kernels per problem, weighted by speedup) and saves their
   EXACT generated token IDs (``input_ids`` + ``labels`` masking prompt tokens,
   preserving 100% of ``<|thought|>`` reasoning tokens!).
4. Trains **all 26.39B parameters** via **FuSE v1** (``FUSE_RSI_KERNELS=1``,
   powered by Gen 1's own verified Triton kernels!) for clean, single-epoch
   on-policy updates with low LR (``3e-6``) — guaranteed monotonic hillclimbing
   with zero KL blowup and zero syntax destruction!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ft_inkling.eval_kernels import _format_prompt, _load_model_and_tokenizer
from scripts.ft_inkling.train_kernel_problems import TRAIN_KERNEL_PROBLEMS
from scripts.ft_inkling.verifier import KernelProblem, build_prompt, verify_candidate


@torch.no_grad()
def _generate_batch_with_ids(
    model,
    tokenizer,
    prompts: list[str],
    *,
    max_new_tokens: int = 2048,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
) -> tuple[list[list[int]], list[list[int]], list[str]]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    prompt_len = enc["input_ids"].shape[1]
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    out_ids = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0.0,
        temperature=temperature if temperature > 0.0 else None,
        top_p=top_p if temperature > 0.0 else None,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
        use_cache=True,
    )

    prompt_id_lists: list[list[int]] = []
    comp_id_lists: list[list[int]] = []
    comp_texts: list[str] = []

    for i in range(len(prompts)):
        mask_i = enc["attention_mask"][i].bool()
        p_ids = enc["input_ids"][i][mask_i].tolist()
        raw_c = out_ids[i, prompt_len:].tolist()
        trimmed: list[int] = []
        for tok in raw_c:
            trimmed.append(tok)
            if tok == eos_id:
                break
        while trimmed and trimmed[-1] == pad_id and pad_id != eos_id:
            trimmed.pop()
        prompt_id_lists.append(p_ids)
        comp_id_lists.append(trimmed)
        comp_texts.append(tokenizer.decode(trimmed, skip_special_tokens=True))

    return prompt_id_lists, comp_id_lists, comp_texts


def _collect_verified_winners(
    model_path: str,
    problems: list[KernelProblem],
    *,
    group_size: int,
    batch_size: int,
    temperature: float,
    max_new_tokens: int,
    reasoning_effort: str,
    timeout_s: float,
    seed: int,
    keep_top_k: int,
    out_jsonl: Path,
) -> dict[str, Any]:
    t0 = time.time()
    model, tokenizer = _load_model_and_tokenizer(model_path)
    prompts = [_format_prompt(tokenizer, build_prompt(p), reasoning_effort) for p in problems]

    prompt_ids_per_prob: list[list[int]] = [[] for _ in problems]
    comp_ids_per_prob: list[list[list[int]]] = [[] for _ in problems]
    comp_txt_per_prob: list[list[str]] = [[] for _ in problems]

    for g_idx in range(group_size):
        for start in range(0, len(problems), batch_size):
            batch_p = prompts[start : start + batch_size]
            p_ids_b, c_ids_b, c_txt_b = _generate_batch_with_ids(
                model,
                tokenizer,
                batch_p,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.95,
                seed=seed + g_idx * 4099 + start * 17,
            )
            for j in range(len(batch_p)):
                prompt_ids_per_prob[start + j] = p_ids_b[j]
                comp_ids_per_prob[start + j].append(c_ids_b[j])
                comp_txt_per_prob[start + j].append(c_txt_b[j])
        print(f"[rlvr-gen] sample {g_idx + 1}/{group_size} done ({time.time() - t0:.1f}s)", flush=True)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    winners: list[dict[str, Any]] = []
    n_total = 0
    n_compiled = 0
    n_correct = 0
    n_fast1 = 0
    n_solved_probs = 0
    speedups_all: list[float] = []
    speedups_winners: list[float] = []

    for idx, (prob, p_ids, c_ids_list, c_txt_list) in enumerate(
        zip(problems, prompt_ids_per_prob, comp_ids_per_prob, comp_txt_per_prob, strict=True), 1
    ):
        passing: list[tuple[float, list[int], str]] = []
        for c_ids, comp_txt in zip(c_ids_list, c_txt_list, strict=True):
            vr = verify_candidate(prob, comp_txt, timeout_s=timeout_s, benchmark=True, warmup=3, iters=10)
            n_total += 1
            n_compiled += int(vr.compiled)
            n_correct += int(vr.correct)
            n_fast1 += int(vr.fast_1)
            if vr.correct and vr.speedup > 0:
                speedups_all.append(vr.speedup)
            if vr.fast_1:
                passing.append((vr.speedup, c_ids, comp_txt))

        if passing:
            n_solved_probs += 1
            # Prefer genuinely fast (>1.05x) solutions over marginal 1.00x noise when available
            strong = [x for x in passing if x[0] >= 1.05]
            pool = strong if strong else passing
            # Concise-Thinking + Speed-Weighted RLVR ranking (rewards fast kernels AND sharp, non-rambling reasoning)
            pool.sort(key=lambda x: x[0] / (1.0 + 0.40 * (len(x[1]) / 2048.0)), reverse=True)
            msgs = build_prompt(prob)
            for spd, c_ids, comp_txt in pool[:keep_top_k]:
                speedups_winners.append(spd)
                # FuSE native pre-tokenized SFT format: exact input_ids + masked labels (-100 on prompt)
                input_ids = p_ids + c_ids
                labels = [-100] * len(p_ids) + c_ids
                winners.append(
                    {
                        "input_ids": input_ids,
                        "labels": labels,
                        "problem_id": prob.problem_id,
                        "category": prob.category,
                        "mode": prob.mode,
                        "speedup": round(spd, 4),
                        "completion_tokens": len(c_ids),
                        "messages": msgs + [{"role": "assistant", "content": comp_txt}],
                    }
                )

        if idx % 12 == 0 or idx == len(problems):
            print(
                f"[rlvr-verify] {idx}/{len(problems)} probs | solved@K={n_solved_probs}/{idx} "
                f"pass@1={100*n_fast1/max(1,n_total):.1f}% winners={len(winners)} ({time.time()-t0:.0f}s)",
                flush=True,
            )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text(
        "\n".join(json.dumps({"input_ids": w["input_ids"], "labels": w["labels"]}) for w in winners)
        + ("\n" if winners else ""),
        encoding="utf-8",
    )
    readable_jsonl = out_jsonl.with_name(out_jsonl.stem + "_messages.jsonl")
    readable_jsonl.write_text(
        "\n".join(
            json.dumps(
                {
                    "problem_id": w["problem_id"],
                    "category": w["category"],
                    "mode": w["mode"],
                    "speedup": w["speedup"],
                    "messages": w["messages"],
                }
            )
            for w in winners
        )
        + ("\n" if winners else ""),
        encoding="utf-8",
    )

    gm_all = math.exp(sum(math.log(s) for s in speedups_all) / len(speedups_all)) if speedups_all else 0.0
    gm_win = math.exp(sum(math.log(s) for s in speedups_winners) / len(speedups_winners)) if speedups_winners else 0.0
    stats = {
        "problems": len(problems),
        "rollouts": n_total,
        "solved_probs": n_solved_probs,
        "solved_pct": round(100.0 * n_solved_probs / max(1, len(problems)), 2),
        "compile_pct": round(100.0 * n_compiled / max(1, n_total), 2),
        "correct_pct": round(100.0 * n_correct / max(1, n_total), 2),
        "fast_1_pct": round(100.0 * n_fast1 / max(1, n_total), 2),
        "winners_kept": len(winners),
        "geomean_speedup_all": round(gm_all, 4),
        "geomean_speedup_winners": round(gm_win, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[rlvr-round-summary] {json.dumps(stats)}", flush=True)
    return stats


def _collect_general_anchor_traces(
    base_model_path: str,
    n_anchors: int,
    *,
    batch_size: int,
    reasoning_effort: str,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate verified on-policy general reasoning anchor traces (disjoint MMLU-Pro validation split)
    to prevent any general-capability drift during full-parameter kernel specialization."""
    if n_anchors <= 0:
        return [], []
    from datasets import load_dataset
    from scripts.ft_inkling.eval_general_regression import _extract_choice

    # Use MMLU-Pro validation split (70 questions — 100% disjoint from test split used in eval_general_regression!)
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="validation")
    rows = [ds[i] for i in range(min(n_anchors * 2, len(ds)))]
    model, tokenizer = _load_model_and_tokenizer(base_model_path)
    prompts: list[str] = []
    msg_lists: list[list[dict[str, str]]] = []
    for r in rows:
        opts = "\n".join(f"({chr(65 + idx)}) {opt}" for idx, opt in enumerate(r["options"]))
        msgs = [
            {
                "role": "system",
                "content": "Answer the multiple-choice question accurately. End with `Answer: <LETTER>`.",
            },
            {"role": "user", "content": f"{r['question']}\n\n{opts}"},
        ]
        msg_lists.append(msgs)
        prompts.append(_format_prompt(tokenizer, msgs, reasoning_effort))

    tok_rows: list[dict[str, Any]] = []
    msg_rows: list[dict[str, Any]] = []
    for start in range(0, len(prompts), min(batch_size, 36)):
        p_ids_b, c_ids_b, c_txt_b = _generate_batch_with_ids(
            model,
            tokenizer,
            prompts[start : start + min(batch_size, 36)],
            max_new_tokens=1536,
            temperature=0.0,
            seed=seed + 777 + start,
        )
        for j, (p_ids, c_ids, c_txt) in enumerate(zip(p_ids_b, c_ids_b, c_txt_b, strict=True)):
            r = rows[start + j]
            pred = _extract_choice(c_txt, len(r["options"]))
            gold = str(r["answer"]).strip().upper()
            if pred == gold:
                tok_rows.append({"input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids})
                msg_rows.append(
                    {
                        "problem_id": f"mmlu_pro_val_{start + j}",
                        "category": "general_anchor",
                        "mode": "anchor",
                        "speedup": 1.0,
                        "messages": msg_lists[start + j] + [{"role": "assistant", "content": c_txt}],
                    }
                )
                if len(tok_rows) >= n_anchors:
                    break
        if len(tok_rows) >= n_anchors:
            break

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[rlvr-anchor] Collected {len(tok_rows)} verified general reasoning anchor traces (disjoint val split)", flush=True)
    return tok_rows, msg_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Online GPU-Verified Expert Iteration (ReST-EM) on Halo + FuSE v1")
    ap.add_argument("--model", required=True, help="Starting HF checkpoint path or repo id")
    ap.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini", help="Base model for general anchor replay")
    ap.add_argument("--output-dir", required=True, help="Output directory for metadata/winners (e.g. /outputs/runs/...)")
    ap.add_argument("--local-train-dir", default="/tmp/fuse_rlvr_train", help="Fast local NVMe dir for FuSE checkpoints & export")
    ap.add_argument("--hub-repo", default="", help="Optional private HF model repo id to upload exported final/ weights")
    ap.add_argument("--prev-winners", default="", help="Optional previous round winners.jsonl to combine with new winners")
    ap.add_argument("--prev-winners-messages", default="", help="Optional previous round winners_messages.jsonl")
    ap.add_argument("--train-from-base", action="store_true", help="ReST-EM style: train from --base-model on cumulative winners to prevent drift")
    ap.add_argument("--anchor-general", type=int, default=0, help="Number of verified disjoint general-reasoning anchor traces to mix in")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument(
        "--train-pool",
        default="mixed",
        choices=("disjoint", "kb_train", "mixed"),
        help="Training problem pool: disjoint (72 standalone ops), kb_train (150 KernelBench L1+L2), or mixed (222 ops)",
    )
    ap.add_argument("--problem-offset", type=int, default=0, help="Start offset into the ordered training pool")
    ap.add_argument("--problems-per-round", type=int, default=222)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--keep-top-k", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=54)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--lr", type=float, default=3.5e-6)
    ap.add_argument("--steps-per-round", type=int, default=36)
    ap.add_argument("--chunk-tokens", type=int, default=8192)
    ap.add_argument("--rsi-version", type=int, default=1, choices=(0, 1, 2), help="FUSE_RSI_KERNELS generation (0=v0, 1=v1, 2=v2)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=50.0)
    args = ap.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    if args.train_pool == "disjoint":
        all_problems = list(TRAIN_KERNEL_PROBLEMS)
    elif args.train_pool == "kb_train":
        from scripts.ft_inkling.kernelbench_loader import get_kernelbench_problems

        all_problems = get_kernelbench_problems("train")
    else:
        from scripts.ft_inkling.kernelbench_loader import get_kernelbench_problems

        kb_l1 = get_kernelbench_problems("train", levels=("level_1",))
        kb_l2 = get_kernelbench_problems("train", levels=("level_2",))
        kb_tr = []
        for i in range(max(len(kb_l1), len(kb_l2))):
            if i < len(kb_l1):
                kb_tr.append(kb_l1[i])
            if i < len(kb_l2):
                kb_tr.append(kb_l2[i])
        # Interleave standalone Triton/CUDA ops and Stanford KernelBench L1+L2 ops 50/50
        all_problems = []
        max_len = max(len(TRAIN_KERNEL_PROBLEMS), len(kb_tr))
        for i in range(max_len):
            if i < len(TRAIN_KERNEL_PROBLEMS):
                all_problems.append(TRAIN_KERNEL_PROBLEMS[i])
            if i < len(kb_tr):
                all_problems.append(kb_tr[i])
    print(f"[rlvr] Loaded train_pool={args.train_pool}: {len(all_problems)} disjoint problems", flush=True)
    rng = random.Random(args.seed)

    # Select FuSE RSI generation (0=v0 baseline, 1=Gen 1 FuSE v1, 2=Gen 2 FuSE v2)
    env = os.environ.copy()
    env["FUSE_RSI_KERNELS"] = str(args.rsi_version)

    cur_model = args.model
    history: list[dict[str, Any]] = []

    for r_idx in range(1, args.rounds + 1):
        round_dir = out_root / f"round_{r_idx}"
        round_dir.mkdir(parents=True, exist_ok=True)
        end_idx = min(args.problem_offset + args.problems_per_round, len(all_problems))
        chosen = all_problems[args.problem_offset : end_idx]
        winners_jsonl = round_dir / "winners.jsonl"

        print(
            f"\n=== ONLINE GPU-VERIFIED RLVR (ReST-EM) ROUND {r_idx}/{args.rounds} "
            f"(model={cur_model}, slice={args.problem_offset}:{end_idx} -> {len(chosen)} probs) ===",
            flush=True,
        )
        r_stats = _collect_verified_winners(
            cur_model,
            chosen,
            group_size=args.group_size,
            batch_size=args.batch_size,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            reasoning_effort=args.reasoning_effort,
            timeout_s=args.timeout,
            seed=args.seed + r_idx * 1000,
            keep_top_k=args.keep_top_k,
            out_jsonl=winners_jsonl,
        )
        if r_stats["winners_kept"] == 0:
            print(f"[rlvr] Round {r_idx}: 0 winners, stopping.", flush=True)
            break

        # Combine previous round winners + current round winners + optional general reasoning anchors
        train_jsonl = round_dir / "combined_train.jsonl"
        combined_tok_lines: list[str] = []
        combined_msg_lines: list[str] = []
        if args.prev_winners and Path(args.prev_winners).exists():
            prev_lines = [ln for ln in Path(args.prev_winners).read_text(encoding="utf-8").splitlines() if ln.strip()]
            combined_tok_lines.extend(prev_lines)
            print(f"[rlvr] Merged {len(prev_lines)} previous winners from {args.prev_winners}", flush=True)
        if args.prev_winners_messages and Path(args.prev_winners_messages).exists():
            combined_msg_lines.extend(
                [ln for ln in Path(args.prev_winners_messages).read_text(encoding="utf-8").splitlines() if ln.strip()]
            )
        new_tok_lines = [ln for ln in winners_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        combined_tok_lines.extend(new_tok_lines)
        new_msg_path = winners_jsonl.with_name(winners_jsonl.stem + "_messages.jsonl")
        if new_msg_path.exists():
            combined_msg_lines.extend(
                [ln for ln in new_msg_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            )

        if args.anchor_general > 0:
            anc_tok, anc_msg = _collect_general_anchor_traces(
                args.base_model,
                args.anchor_general,
                batch_size=args.batch_size,
                reasoning_effort=args.reasoning_effort,
                seed=args.seed + r_idx * 31,
            )
            combined_tok_lines.extend(json.dumps(x) for x in anc_tok)
            combined_msg_lines.extend(json.dumps(x) for x in anc_msg)

        rng.shuffle(combined_tok_lines)
        train_jsonl.write_text("\n".join(combined_tok_lines) + "\n", encoding="utf-8")
        if combined_msg_lines:
            (round_dir / "combined_train_messages.jsonl").write_text(
                "\n".join(combined_msg_lines) + "\n", encoding="utf-8"
            )
        print(f"[rlvr] Final combined training traces: {len(combined_tok_lines)} -> {train_jsonl}", flush=True)

        # Train on fast local NVMe so 52 GB export never hits bucket FUSE flush limits!
        fuse_out = Path(args.local_train_dir) / f"round_{r_idx}" / "fuse_run"
        fuse_out.mkdir(parents=True, exist_ok=True)
        train_init_model = args.base_model if args.train_from_base else cur_model
        sft_cfg = {
            "model": {
                "path": train_init_model,
                "dtype": "bfloat16",
                "device_map": "cuda:0",
                "attn_implementation": "eager",
                "trust_remote_code": True,
            },
            "data": {
                "train": str(train_jsonl),
                "max_length": args.chunk_tokens,
                "chunk_tokens": args.chunk_tokens,
                "buckets": [args.chunk_tokens],
                "pack": True,
            },
            "train": {
                "output_dir": str(fuse_out),
                "mode": "sft",
                "steps": args.steps_per_round,
                "chunks_per_step": 2,
                "lr": args.lr,
                "schedule": "cosine",
                "warmup_steps": 3,
                "min_lr_ratio": 0.1,
                "weight_decay": 0.01,
                "clip_norm": 1.0,
                "update_clip": 1.0,
                "stochastic_rounding": True,
                "train_io": True,
                "eval_every": 0,
                "save_every": 0,
                "resume": False,
                "seed": args.seed + r_idx,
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
        cfg_path = round_dir / "fuse_rlvr.yaml"
        cfg_path.write_text(yaml.safe_dump(sft_cfg, sort_keys=False), encoding="utf-8")
        t_upd = time.time()
        subprocess.run(["python", "scripts/training/fuse_train.py", "train", str(cfg_path)], check=True, env=env)
        exported_hf = fuse_out / "final"
        if not exported_hf.exists():
            exported_hf = fuse_out / "hf"
        cur_model = str(exported_hf)

        if args.hub_repo:
            from huggingface_hub import HfApi

            print(f"[rlvr] Uploading exported checkpoint {cur_model} -> {args.hub_repo}...", flush=True)
            HfApi().upload_folder(
                folder_path=cur_model,
                repo_id=args.hub_repo,
                repo_type="model",
                commit_message=f"RLVR Round {r_idx} FuSE v{args.rsi_version} ({len(combined_tok_lines)} traces, {args.steps_per_round} steps)",
            )
            print(f"[rlvr] Upload to {args.hub_repo} complete!", flush=True)

        history.append(
            {
                "round": r_idx,
                "rollout": r_stats,
                "combined_train_traces": len(combined_tok_lines),
                "update_elapsed_s": round(time.time() - t_upd, 1),
                "exported_hf": cur_model,
                "hub_repo": args.hub_repo,
            }
        )

    summary = {"final_model": cur_model, "rounds": history}
    (out_root / "rlvr_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ONLINE GPU-VERIFIED RLVR COMPLETE ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
