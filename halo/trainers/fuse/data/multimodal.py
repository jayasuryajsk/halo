"""Multimodal (vision + text) data schema and chunk collation helpers.

Builds layer-0 multimodal chunks where visual token embeddings (pre-projected
``image_embeds`` or raw ``pixel_values`` + ``image_grid_thw``) are injected at
``image_token_id`` placeholder positions prior to layer-0 anchor capture, while
keeping text ``embed_tokens`` trainable and visual positions cleanly frozen.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ..engine.engine import MultimodalChunk, MultimodalInput
from .sft import IGNORE, encode


@dataclass
class MultimodalExample:
    """One vision + text training example (supports both SFT and GRPO)."""

    input_ids: list[int]
    labels: list[int]
    image_embeds: torch.Tensor | None = None  # [N_img_tokens, hidden_size]
    image_token_id: int | None = None
    advantage: float | None = None
    old_logprobs: list[float] | None = None
    ref_logprobs: list[float] | None = None

    def __len__(self) -> int:
        return len(self.input_ids)

    @property
    def num_image_tokens(self) -> int:
        if self.image_embeds is not None:
            return int(self.image_embeds.shape[0])
        if self.image_token_id is not None:
            return sum(1 for tok in self.input_ids if tok == self.image_token_id)
        return 0


def _load_image_embeds(value: Any) -> torch.Tensor | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, (str, Path)):
        path = Path(value)
        if path.suffix == ".npy":
            import numpy as np

            return torch.from_numpy(np.load(path))
        loaded = torch.load(path, weights_only=True)
        if isinstance(loaded, torch.Tensor):
            return loaded
        raise ValueError(f"expected Tensor in {path}, got {type(loaded).__name__}")
    return torch.as_tensor(value, dtype=torch.float32)


def encode_multimodal(
    record: dict[str, Any],
    tokenizer: Any = None,
    *,
    image_token_id: int,
    supervise: str = "last",
    template_kwargs: dict[str, Any] | None = None,
    max_length: int | None = None,
) -> MultimodalExample | None:
    """Encode a multimodal record into a :class:`MultimodalExample`.

    Accepted record forms:
    * Pre-tokenized: ``{"input_ids": [...], "labels": [...], "image_embeds": Tensor | path}``.
    * Chat / prompt-completion: ``{"messages": [...]}`` or ``{"prompt": ..., "completion": ...}``
      plus ``"image_embeds"``. If placeholder ``image_token_id`` tokens are not already in
      ``input_ids``, ``num_image_tokens`` placeholders are prepended (with ``IGNORE`` labels).
    """
    image_embeds = _load_image_embeds(record.get("image_embeds"))
    if "input_ids" in record and "labels" in record:
        ids = [int(x) for x in record["input_ids"]]
        labels = [int(x) for x in record["labels"]]
    else:
        if tokenizer is None:
            raise ValueError("tokenizer is required when record does not provide 'input_ids'+'labels'")
        ex = encode(
            record,
            tokenizer,
            supervise=supervise,
            template_kwargs=template_kwargs,
            max_length=None,
        )
        if ex is None:
            return None
        ids, labels = list(ex.input_ids), list(ex.labels)
        if image_embeds is not None:
            n_img = int(image_embeds.shape[0])
            existing = sum(1 for t in ids if t == image_token_id)
            if existing == 0:
                ids = [int(image_token_id)] * n_img + ids
                labels = [IGNORE] * n_img + labels

    # Never supervise predicting a visual placeholder token
    labels = [IGNORE if t == image_token_id else lbl for t, lbl in zip(ids, labels, strict=True)]
    if labels:
        labels[0] = IGNORE

    if max_length is not None and len(ids) > max_length:
        ids = ids[:max_length]
        labels = labels[:max_length]
        if image_embeds is not None:
            n_kept = sum(1 for t in ids if t == image_token_id)
            image_embeds = image_embeds[:n_kept]

    if image_embeds is not None:
        n_placeholders = sum(1 for t in ids if t == image_token_id)
        if int(image_embeds.shape[0]) != n_placeholders:
            raise ValueError(
                f"image_embeds count ({image_embeds.shape[0]}) != placeholder tokens ({n_placeholders})"
            )

    if not any(lbl != IGNORE for lbl in labels[1:]):
        return None
    adv = float(record["advantage"]) if "advantage" in record and record["advantage"] is not None else None
    return MultimodalExample(
        input_ids=ids,
        labels=labels,
        image_embeds=image_embeds,
        image_token_id=int(image_token_id),
        advantage=adv,
    )


def collate_multimodal(
    examples: list[MultimodalExample],
    *,
    pad_id: int,
    image_token_id: int | None = None,
    pack: bool = False,
    width: int | None = None,
) -> tuple[MultimodalChunk, torch.Tensor | None]:
    """Collate :class:`MultimodalExample` items into one :class:`MultimodalChunk`.

    When ``pack=False``, builds one row per example (right-padded to ``width`` or
    ``max(len(e))``). When ``pack=True``, packs all examples into a single row
    (or splits across rows of ``width`` when ``width`` is specified) with resetting
    ``position_ids`` and concatenated ``image_embeds`` in exact scan order.

    Returns ``(chunk, advantages_or_None)``.
    """
    if not examples:
        raise ValueError("collate_multimodal requires at least one example")
    tok_id = image_token_id
    if tok_id is None:
        tok_id = next((e.image_token_id for e in examples if e.image_token_id is not None), None)
    if tok_id is None:
        raise ValueError("image_token_id must be specified on examples or collate_multimodal()")

    if pack:
        if width is None:
            rows = [examples]
            row_width = sum(len(e) for e in examples)
        else:
            rows = []
            cur: list[MultimodalExample] = []
            cur_len = 0
            for ex in examples:
                if len(ex) > width:
                    raise ValueError(f"example length {len(ex)} exceeds packed width {width}")
                if cur and cur_len + len(ex) > width:
                    rows.append(cur)
                    cur = []
                    cur_len = 0
                cur.append(ex)
                cur_len += len(ex)
            if cur:
                rows.append(cur)
            row_width = width
    else:
        rows = [[ex] for ex in examples]
        row_width = max(max(len(ex) for ex in examples), width or 0)

    n_rows = len(rows)
    ids = torch.full((n_rows, row_width), pad_id, dtype=torch.long)
    labels = torch.full((n_rows, row_width), IGNORE, dtype=torch.long)
    positions = torch.zeros((n_rows, row_width), dtype=torch.long) if pack else None
    has_adv = all(e.advantage is not None for e in examples)
    adv = torch.zeros((n_rows, row_width), dtype=torch.float32) if has_adv else None
    embed_parts: list[torch.Tensor] = []

    for r, row in enumerate(rows):
        at = 0
        for ex in row:
            end = at + len(ex)
            ids[r, at:end] = torch.tensor(ex.input_ids, dtype=torch.long)
            labels[r, at:end] = torch.tensor(ex.labels, dtype=torch.long)
            labels[r, at] = IGNORE
            if positions is not None:
                positions[r, at:end] = torch.arange(len(ex), dtype=torch.long)
            if adv is not None and ex.advantage is not None:
                adv[r, at:end] = float(ex.advantage)
            if ex.image_embeds is not None and ex.image_embeds.shape[0] > 0:
                embed_parts.append(ex.image_embeds)
            at = end
        if positions is not None:
            positions[r, at:] = torch.arange(row_width - at, dtype=torch.long)

    image_embeds = torch.cat(embed_parts, dim=0) if embed_parts else None
    mm = MultimodalInput(image_embeds=image_embeds, image_token_id=int(tok_id)) if image_embeds is not None else None
    chunk = MultimodalChunk(input_ids=ids, labels=labels, position_ids=positions, multimodal=mm)
    return chunk, adv
