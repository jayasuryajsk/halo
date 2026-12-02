"""GRPO / CISPO rollout data loading and grouped batching.

Accepted JSONL record shapes:

* ``{"prompt_ids": [int, ...], "completions": [[int, ...], ...] | ["...", ...],
     "rewards": [float, ...] | "advantages": [float, ...], ...}``
* ``{"messages": [{"role": ..., "content": ...}, ...],
     "completions": ["...", ...] | [{"role": "assistant", "content": "..."}, ...],
     "rewards": [float, ...] | "advantages": [float, ...], ...}``
* ``{"prompt": "...", "completions": ["...", ...],
     "rewards": [float, ...] | "advantages": [float, ...], ...}``

Optional per-completion fields: ``old_logprobs`` and ``ref_logprobs`` (either full-sequence
lists aligned with ``input_ids`` or completion-length lists aligned with completion tokens).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .batching import BatcherState, Chunk
from .sft import IGNORE, read_jsonl


@dataclass
class GRPOExample:
    input_ids: list[int]
    labels: list[int]
    advantage: float
    token_advantages: list[float] | None = None
    old_logprobs: list[float] | None = None
    ref_logprobs: list[float] | None = None

    def __len__(self) -> int:
        return len(self.input_ids)

    @property
    def supervised(self) -> int:
        return sum(1 for label in self.labels[1:] if label != IGNORE)


def compute_group_advantages(
    rewards: list[float],
    *,
    eps: float = 1e-8,
    normalize_std: bool = True,
) -> list[float]:
    """Standard GRPO group-relative advantage normalization: ``(r - mean) / (std + eps)``."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    if not normalize_std:
        return [float(r - mean) for r in rewards]
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(var)
    if std < eps:
        return [0.0] * len(rewards)
    return [float((r - mean) / (std + eps)) for r in rewards]


def _align_per_token_floats(
    values: list[float] | None,
    prompt_len: int,
    comp_len: int,
    total_len: int,
) -> list[float] | None:
    if values is None:
        return None
    if len(values) == total_len:
        return [float(v) for v in values]
    if len(values) == comp_len:
        return [0.0] * prompt_len + [float(v) for v in values]
    raise ValueError(
        f"per-token sequence length {len(values)} matches neither full length {total_len} "
        f"nor completion length {comp_len}"
    )


def _encode_prompt(
    record: dict[str, Any],
    tokenizer: Any,
    template_kwargs: dict[str, Any],
) -> list[int]:
    if "prompt_ids" in record:
        return [int(x) for x in record["prompt_ids"]]
    if "messages" in record:
        if tokenizer is None:
            raise ValueError("tokenizer is required to encode 'messages' rollout records")
        rendered = tokenizer.apply_chat_template(
            record["messages"],
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )
        return list(tokenizer(rendered, add_special_tokens=False)["input_ids"])
    if "prompt" in record:
        if tokenizer is None:
            raise ValueError("tokenizer is required to encode 'prompt' rollout records")
        return list(tokenizer(record["prompt"], add_special_tokens=True)["input_ids"])
    raise ValueError("rollout record needs 'prompt_ids', 'messages', or 'prompt'")


def _encode_completion(
    completion: Any,
    tokenizer: Any,
    *,
    add_eos: bool,
) -> list[int]:
    if isinstance(completion, list):
        return [int(x) for x in completion]
    if isinstance(completion, dict):
        completion = completion.get("content", "")
    if not isinstance(completion, str):
        raise ValueError(f"unsupported completion type {type(completion).__name__}")
    if tokenizer is None:
        raise ValueError("tokenizer is required to encode text completions")
    text = completion
    if add_eos and getattr(tokenizer, "eos_token", None):
        if not text.endswith(tokenizer.eos_token):
            text = text + tokenizer.eos_token
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def encode_rollout_group(
    record: dict[str, Any],
    tokenizer: Any = None,
    *,
    max_length: int | None = None,
    template_kwargs: dict[str, Any] | None = None,
    add_eos: bool = True,
    group_size: int | None = None,
    normalize_std: bool = True,
) -> list[GRPOExample]:
    """Encode one grouped rollout JSONL record into a list of :class:`GRPOExample`."""
    template_kwargs = template_kwargs or {}
    completions = record.get("completions")
    if not isinstance(completions, list) or not completions:
        raise ValueError("rollout record requires a non-empty 'completions' list")

    raw_advantages = record.get("advantages")
    raw_rewards = record.get("rewards")
    if raw_advantages is None and raw_rewards is None:
        raise ValueError("rollout record requires 'advantages' or 'rewards'")

    if group_size is not None and group_size > 0:
        completions = completions[:group_size]
        if raw_advantages is not None:
            raw_advantages = raw_advantages[:group_size]
        if raw_rewards is not None:
            raw_rewards = raw_rewards[:group_size]

    if raw_advantages is not None:
        if len(raw_advantages) != len(completions):
            raise ValueError("len(advantages) must match len(completions)")
        advantages = [float(a) if not isinstance(a, list) else 0.0 for a in raw_advantages]
        token_advs_raw = [a if isinstance(a, list) else None for a in raw_advantages]
    else:
        assert raw_rewards is not None
        if len(raw_rewards) != len(completions):
            raise ValueError("len(rewards) must match len(completions)")
        advantages = compute_group_advantages(
            [float(r) for r in raw_rewards], normalize_std=normalize_std
        )
        token_advs_raw = [None] * len(completions)

    old_lps_raw = record.get("old_logprobs")
    ref_lps_raw = record.get("ref_logprobs")
    if old_lps_raw is not None and group_size is not None and group_size > 0:
        old_lps_raw = old_lps_raw[:group_size]
    if ref_lps_raw is not None and group_size is not None and group_size > 0:
        ref_lps_raw = ref_lps_raw[:group_size]

    prompt_ids = _encode_prompt(record, tokenizer, template_kwargs)
    out: list[GRPOExample] = []
    for i, comp in enumerate(completions):
        comp_ids = _encode_completion(comp, tokenizer, add_eos=add_eos)
        if not comp_ids:
            continue
        ids = prompt_ids + comp_ids
        labels = [IGNORE] * len(prompt_ids) + list(comp_ids)
        if labels:
            labels[0] = IGNORE  # position 0 is never predicted
        old_lp = _align_per_token_floats(
            old_lps_raw[i] if old_lps_raw is not None else None,
            len(prompt_ids), len(comp_ids), len(ids),
        )
        ref_lp = _align_per_token_floats(
            ref_lps_raw[i] if ref_lps_raw is not None else None,
            len(prompt_ids), len(comp_ids), len(ids),
        )
        tok_adv = _align_per_token_floats(
            token_advs_raw[i], len(prompt_ids), len(comp_ids), len(ids)
        )
        if max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]
            labels = labels[:max_length]
            if old_lp is not None:
                old_lp = old_lp[:max_length]
            if ref_lp is not None:
                ref_lp = ref_lp[:max_length]
            if tok_adv is not None:
                tok_adv = tok_adv[:max_length]
        if not any(label != IGNORE for label in labels[1:]):
            continue
        out.append(
            GRPOExample(
                input_ids=ids,
                labels=labels,
                advantage=advantages[i],
                token_advantages=tok_adv,
                old_logprobs=old_lp,
                ref_logprobs=ref_lp,
            )
        )
    return out


def load_grpo_examples(
    path: str | Path,
    tokenizer: Any = None,
    *,
    max_length: int | None = None,
    template_kwargs: dict[str, Any] | None = None,
    group_size: int | None = None,
    normalize_std: bool = True,
    limit: int | None = None,
) -> tuple[list[GRPOExample], dict[str, int]]:
    """Load grouped GRPO / CISPO rollouts from JSONL."""
    examples: list[GRPOExample] = []
    stats = {"groups": 0, "kept": 0, "dropped": 0}
    for record in read_jsonl(path):
        stats["groups"] += 1
        group = encode_rollout_group(
            record,
            tokenizer,
            max_length=max_length,
            template_kwargs=template_kwargs,
            group_size=group_size,
            normalize_std=normalize_std,
        )
        if not group:
            stats["dropped"] += 1
            continue
        examples.extend(group)
        stats["kept"] += len(group)
        if limit is not None and len(examples) >= limit:
            examples = examples[:limit]
            break
    return examples, stats


class GRPOBatcher:
    """Bucketed / packed batcher for :class:`GRPOExample` rollouts.

    Mirrors :class:`fuse.data.Batcher` (deterministic epoch/cursor state, optional
    sequence packing) and yields ``(chunks, advantages, old_logprobs, ref_logprobs)``.
    """

    def __init__(
        self,
        examples: list[GRPOExample],
        *,
        chunk_tokens: int,
        buckets: list[int],
        pad_id: int,
        seed: int = 0,
        shuffle: bool = True,
        pack: bool = False,
    ) -> None:
        if not examples:
            raise ValueError("no GRPO examples")
        self.buckets = sorted(buckets)
        too_long = [len(e) for e in examples if len(e) > self.buckets[-1]]
        if too_long:
            raise ValueError(
                f"{len(too_long)} examples exceed the largest bucket {self.buckets[-1]} "
                f"(longest {max(too_long)})"
            )
        if chunk_tokens < self.buckets[-1]:
            raise ValueError("chunk_tokens must be at least the largest bucket")
        self.examples = examples
        self.chunk_tokens = chunk_tokens
        self.pad_id = pad_id
        self.seed = seed
        self.shuffle = shuffle
        self.pack = pack
        self.has_old_logprobs = all(e.old_logprobs is not None for e in examples)
        self.has_ref_logprobs = all(e.ref_logprobs is not None for e in examples)
        self.real_tokens = 0
        self.slot_tokens = 0
        self.state = BatcherState()
        self._epoch_chunks: list[list[list[int]]] | None = None
        self._epoch_of_chunks = -1

    def width_for(self, length: int) -> int:
        for width in self.buckets:
            if length <= width:
                return width
        raise ValueError(f"length {length} exceeds every bucket")

    def _plan_epoch(self, epoch: int) -> list[list[list[int]]]:
        order = list(range(len(self.examples)))
        rng = random.Random(f"grpo:{self.seed}:{epoch}")
        if self.shuffle:
            rng.shuffle(order)
        chunks = self._plan_packed(order) if self.pack else self._plan_bucketed(order)
        if self.shuffle:
            rng.shuffle(chunks)
        return chunks

    def _plan_bucketed(self, order: list[int]) -> list[list[list[int]]]:
        queues: dict[int, list[int]] = {width: [] for width in self.buckets}
        chunks: list[list[list[int]]] = []
        for index in order:
            width = self.width_for(len(self.examples[index]))
            queue = queues[width]
            queue.append(index)
            if len(queue) == self.chunk_tokens // width:
                chunks.append([[i] for i in queue])
                queue.clear()
        for queue in queues.values():
            if queue:
                chunks.append([[i] for i in queue])
        return chunks

    def _plan_packed(self, order: list[int], window: int = 64) -> list[list[list[int]]]:
        width = self.buckets[-1]
        n_rows = self.chunk_tokens // width
        rows: list[list[int]] = []
        free: list[int] = []
        for index in order:
            length = len(self.examples[index])
            first = max(0, len(rows) - window)
            row = next((r for r in range(first, len(rows)) if free[r] >= length), None)
            if row is None:
                rows.append([])
                free.append(width)
                row = len(rows) - 1
            rows[row].append(index)
            free[row] -= length
        return [rows[at : at + n_rows] for at in range(0, len(rows), n_rows)]

    def _chunks(self) -> list[list[list[int]]]:
        if self._epoch_of_chunks != self.state.epoch:
            self._epoch_chunks = self._plan_epoch(self.state.epoch)
            self._epoch_of_chunks = self.state.epoch
        return self._epoch_chunks  # type: ignore[return-value]

    def collate(
        self, rows: list[list[int]]
    ) -> tuple[Chunk, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        lengths = [sum(len(self.examples[i]) for i in row) for row in rows]
        width = self.width_for(max(lengths))
        n_rows = len(rows)
        ids = torch.full((n_rows, width), self.pad_id, dtype=torch.long)
        labels = torch.full((n_rows, width), IGNORE, dtype=torch.long)
        positions = torch.zeros((n_rows, width), dtype=torch.long)
        adv = torch.zeros((n_rows, width), dtype=torch.float32)
        old_lp = torch.zeros((n_rows, width), dtype=torch.float32) if self.has_old_logprobs else None
        ref_lp = torch.zeros((n_rows, width), dtype=torch.float32) if self.has_ref_logprobs else None

        for r, row in enumerate(rows):
            at = 0
            for index in row:
                ex = self.examples[index]
                end = at + len(ex)
                ids[r, at:end] = torch.tensor(ex.input_ids, dtype=torch.long)
                labels[r, at:end] = torch.tensor(ex.labels, dtype=torch.long)
                labels[r, at] = IGNORE  # never predict across document boundary
                positions[r, at:end] = torch.arange(len(ex), dtype=torch.long)
                if ex.token_advantages is not None:
                    adv[r, at:end] = torch.tensor(ex.token_advantages, dtype=torch.float32)
                else:
                    adv[r, at:end] = float(ex.advantage)
                if old_lp is not None and ex.old_logprobs is not None:
                    old_lp[r, at:end] = torch.tensor(ex.old_logprobs, dtype=torch.float32)
                if ref_lp is not None and ex.ref_logprobs is not None:
                    ref_lp[r, at:end] = torch.tensor(ex.ref_logprobs, dtype=torch.float32)
                at = end
            positions[r, at:] = torch.arange(width - at, dtype=torch.long)
        self.real_tokens += sum(lengths)
        self.slot_tokens += ids.numel()
        chunk: Chunk = (ids, labels, positions) if self.pack else (ids, labels)
        return chunk, adv, old_lp, ref_lp

    def take(
        self, n: int
    ) -> tuple[
        list[Chunk],
        list[torch.Tensor],
        list[torch.Tensor | None] | None,
        list[torch.Tensor | None] | None,
    ]:
        chunks: list[Chunk] = []
        advs: list[torch.Tensor] = []
        old_lps: list[torch.Tensor | None] = []
        ref_lps: list[torch.Tensor | None] = []
        while len(chunks) < n:
            planned = self._chunks()
            if self.state.cursor >= len(planned):
                self.state = BatcherState(self.state.epoch + 1, 0)
                continue
            ch, adv, olp, rlp = self.collate(planned[self.state.cursor])
            chunks.append(ch)
            advs.append(adv)
            old_lps.append(olp)
            ref_lps.append(rlp)
            self.state.cursor += 1
        return (
            chunks,
            advs,
            old_lps if self.has_old_logprobs else None,
            ref_lps if self.has_ref_logprobs else None,
        )

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.state.epoch, "cursor": self.state.cursor}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.state = BatcherState(int(state["epoch"]), int(state["cursor"]))
