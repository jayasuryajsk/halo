"""Learning-rate schedules (pure functions of the step index)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Schedule:
    lr: float
    warmup_steps: int = 0
    total_steps: int | None = None
    kind: str = "constant"  # constant | cosine | linear
    min_ratio: float = 0.1

    def __post_init__(self) -> None:
        if self.kind not in ("constant", "cosine", "linear"):
            raise ValueError(f"unknown schedule {self.kind!r}")
        if self.kind != "constant" and not self.total_steps:
            raise ValueError(f"{self.kind} schedule needs total_steps")

    def __call__(self, step: int) -> float:
        """Learning rate for 0-based ``step``."""
        if self.warmup_steps and step < self.warmup_steps:
            return self.lr * (step + 1) / self.warmup_steps
        if self.kind == "constant":
            return self.lr
        span = max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, (step - self.warmup_steps) / span)
        floor = self.lr * self.min_ratio
        if self.kind == "cosine":
            return floor + (self.lr - floor) * 0.5 * (1 + math.cos(math.pi * progress))
        return self.lr - (self.lr - floor) * progress
