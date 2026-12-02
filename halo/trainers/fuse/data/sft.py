"""Supervised fine-tuning examples: JSON lines to (input_ids, labels).

Accepted record shapes:

* ``{"messages": [{"role": ..., "content": ...}, ...]}`` rendered with the
  tokenizer's chat template; assistant turns are supervised.
* ``{"prompt": "...", "completion": "..."}``; only the completion is supervised.

Masking is done on the *rendered text*, then mapped to tokens through the fast
tokenizer's offsets, so templates that rewrite earlier turns (for example
inserting empty ``<think></think>`` blocks) still mask correctly.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IGNORE = -100


@dataclass
class Example:
    input_ids: list[int]
    labels: list[int]

    def __len__(self) -> int:
        return len(self.input_ids)

    @property
    def supervised(self) -> int:
        return sum(1 for label in self.labels if label != IGNORE)


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({error})") from error


def _render(tokenizer, messages, add_generation_prompt: bool, template_kwargs: dict) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=add_generation_prompt,
                                         **template_kwargs)


def _assistant_spans(tokenizer, messages: list[dict], supervise: str,
                     template_kwargs: dict) -> tuple[str, list[tuple[int, int]]]:
    """Rendered conversation and the character spans to supervise."""
    full = _render(tokenizer, messages, False, template_kwargs)
    assistant_turns = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if not assistant_turns:
        raise ValueError("conversation has no assistant turn")
    if supervise == "last":
        assistant_turns = assistant_turns[-1:]
    elif supervise != "all":
        raise ValueError(f"supervise must be 'last' or 'all', not {supervise!r}")
    spans = []
    for turn in assistant_turns:
        prefix = _render(tokenizer, messages[:turn], True, template_kwargs)
        upto = _render(tokenizer, messages[: turn + 1], False, template_kwargs)
        if full.startswith(upto) and upto.startswith(prefix):
            spans.append((len(prefix), len(upto)))
            continue
        # The template rewrites history (common with reasoning models). Fall
        # back to locating this turn's content in the full rendering.
        content = messages[turn].get("content") or ""
        if turn != assistant_turns[-1] or not content:
            raise ValueError("chat template is not prefix-stable; use supervise='last'")
        start = full.rfind(content)
        if start < 0:
            raise ValueError("could not locate the assistant reply in the rendered template")
        spans.append((start, len(full)))
    return full, spans


def _token_labels(tokenizer, text: str, spans: list[tuple[int, int]],
                  add_special_tokens: bool = False) -> tuple[list[int], list[int]]:
    if not getattr(tokenizer, "is_fast", False):
        raise TypeError("FuSE needs a fast tokenizer (offset mapping) to mask prompts")
    encoded = tokenizer(text, add_special_tokens=add_special_tokens, return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    labels = []
    for token, (start, end) in zip(ids, encoded["offset_mapping"], strict=True):
        inside = any(start >= s and end <= e and end > start for s, e in spans)
        labels.append(token if inside else IGNORE)
    return ids, labels


def encode(record: dict[str, Any], tokenizer, *, supervise: str = "last",
           template_kwargs: dict | None = None, max_length: int | None = None,
           add_eos: bool = True) -> Example | None:
    """Tokenise one record; ``None`` if nothing is left to supervise."""
    template_kwargs = template_kwargs or {}
    if "input_ids" in record and "labels" in record:
        ids = [int(x) for x in record["input_ids"]]
        labels = [int(x) for x in record["labels"]]
    elif "messages" in record:
        text, spans = _assistant_spans(tokenizer, record["messages"], supervise, template_kwargs)
        ids, labels = _token_labels(tokenizer, text, spans)
    elif "prompt" in record and "completion" in record:
        prompt, completion = record["prompt"], record["completion"]
        if add_eos and tokenizer.eos_token:
            completion = completion + tokenizer.eos_token
        text = prompt + completion
        # Plain text has no template, so let the tokenizer add BOS etc.; special
        # tokens have empty offsets and are never supervised.
        ids, labels = _token_labels(tokenizer, text, [(len(prompt), len(text))],
                                    add_special_tokens=True)
    else:
        raise ValueError("record needs 'messages' or 'prompt'+'completion'")
    if max_length is not None and len(ids) > max_length:
        ids, labels = ids[:max_length], labels[:max_length]
    example = Example(ids, labels)
    # A label at position 0 is never predicted (there is no token before it).
    return example if any(label != IGNORE for label in labels[1:]) else None


def load_examples(path: str | Path, tokenizer, *, supervise: str = "last",
                  template_kwargs: dict | None = None, max_length: int | None = None,
                  limit: int | None = None) -> tuple[list[Example], dict[str, int]]:
    examples: list[Example] = []
    stats = {"records": 0, "kept": 0, "dropped": 0}
    for record in read_jsonl(path):
        stats["records"] += 1
        example = encode(record, tokenizer, supervise=supervise, template_kwargs=template_kwargs,
                         max_length=max_length)
        if example is None:
            stats["dropped"] += 1
            continue
        examples.append(example)
        stats["kept"] += 1
        if limit is not None and len(examples) >= limit:
            break
    return examples, stats


def iter_lengths(examples: Iterable[Example]) -> list[int]:
    return [len(example) for example in examples]
