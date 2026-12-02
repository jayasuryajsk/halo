"""Turn examples into fixed-budget chunks of shape ``[rows, width]``.

Each example goes to the smallest bucket width that fits it; a chunk holds
``chunk_tokens // width`` rows of one width, right-padded, so every chunk costs
about the same memory regardless of sequence length. The order is a
deterministic function of (seed, epoch), and the position can be saved and
restored, so resumed runs see exactly the data they would have seen.

With ``pack=True`` several examples share a row instead: each row of the
largest bucket is filled first-fit (over a window of recent rows), and the chunk carries a third tensor of
per-example ``position_ids`` (restarting at 0 for every example, and for the
padding tail). Attention is then block-diagonal per example and the first
label of every example is ignored, so the loss and gradients equal training
on the same examples unpacked.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from .sft import IGNORE, Example

#: ``(input_ids, labels)``, or ``(input_ids, labels, position_ids)`` when packed.
Chunk = tuple[torch.Tensor, ...]


@dataclass
class BatcherState:
    epoch: int = 0
    cursor: int = 0


class Batcher:
    def __init__(self, examples: list[Example], *, chunk_tokens: int, buckets: list[int],
                 pad_id: int, seed: int = 0, shuffle: bool = True,
                 pack: bool = False) -> None:
        if not examples:
            raise ValueError("no examples")
        self.buckets = sorted(buckets)
        too_long = [len(e) for e in examples if len(e) > self.buckets[-1]]
        if too_long:
            raise ValueError(f"{len(too_long)} examples exceed the largest bucket "
                             f"{self.buckets[-1]} (longest {max(too_long)}); raise max_length "
                             "handling or add a bucket")
        if chunk_tokens < self.buckets[-1]:
            raise ValueError("chunk_tokens must be at least the largest bucket")
        self.examples = examples
        self.chunk_tokens = chunk_tokens
        self.pad_id = pad_id
        self.seed = seed
        self.shuffle = shuffle
        self.pack = pack
        #: Example tokens and row slots handed out so far (padding = 1 - real/slots).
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
        """Chunks as lists of rows, each row a list of example indices."""
        order = list(range(len(self.examples)))
        rng = random.Random(f"{self.seed}:{epoch}")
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
        for queue in queues.values():  # flush the partial chunks at epoch end
            if queue:
                chunks.append([[i] for i in queue])
        return chunks

    def _plan_packed(self, order: list[int], window: int = 64) -> list[list[list[int]]]:
        """First-fit into the last ``window`` rows, then cut rows into chunks."""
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
        return [rows[at:at + n_rows] for at in range(0, len(rows), n_rows)]

    def _chunks(self) -> list[list[list[int]]]:
        if self._epoch_of_chunks != self.state.epoch:
            self._epoch_chunks = self._plan_epoch(self.state.epoch)
            self._epoch_of_chunks = self.state.epoch
        return self._epoch_chunks  # type: ignore[return-value]

    def collate(self, rows: list[list[int]]) -> Chunk:
        lengths = [sum(len(self.examples[i]) for i in row) for row in rows]
        width = self.width_for(max(lengths))
        ids = torch.full((len(rows), width), self.pad_id, dtype=torch.long)
        labels = torch.full((len(rows), width), IGNORE, dtype=torch.long)
        positions = torch.zeros((len(rows), width), dtype=torch.long)
        for r, row in enumerate(rows):
            at = 0
            for index in row:
                example = self.examples[index]
                end = at + len(example)
                ids[r, at:end] = torch.tensor(example.input_ids)
                labels[r, at:end] = torch.tensor(example.labels)
                labels[r, at] = IGNORE  # never predicted from the previous example
                positions[r, at:end] = torch.arange(len(example))
                at = end
            positions[r, at:] = torch.arange(width - at)
        self.real_tokens += sum(lengths)
        self.slot_tokens += ids.numel()
        if self.pack:
            return ids, labels, positions
        return ids, labels

    def take(self, n: int) -> list[Chunk]:
        """The next ``n`` chunks, rolling into the next epoch as needed."""
        out = []
        while len(out) < n:
            chunks = self._chunks()
            if self.state.cursor >= len(chunks):
                self.state = BatcherState(self.state.epoch + 1, 0)
                continue
            out.append(self.collate(chunks[self.state.cursor]))
            self.state.cursor += 1
        return out

    def all_chunks(self) -> list[Chunk]:
        """Every example once, in a fixed order (for evaluation)."""
        return [self.collate(rows) for rows in self._plan_epoch(0)]

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.state.epoch, "cursor": self.state.cursor}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.state = BatcherState(int(state["epoch"]), int(state["cursor"]))
