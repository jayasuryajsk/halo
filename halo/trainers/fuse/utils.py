"""Small shared helpers: device/stream context managers, event logging, timing."""

from __future__ import annotations

import contextlib
import json
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TextIO

import torch


def device_ctx(device: torch.device):
    """Make ``device`` current for CUDA launches; a no-op elsewhere."""
    if device.type == "cuda":
        return torch.cuda.device(device)
    return contextlib.nullcontext()


def stream_ctx(stream: torch.cuda.Stream | None):
    return torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()


def synchronize(devices: Iterable[torch.device]) -> None:
    for device in devices:
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def unique_devices(devices: Sequence[torch.device]) -> list[torch.device]:
    seen: list[torch.device] = []
    for device in devices:
        if device not in seen:
            seen.append(device)
    return seen


class WorkerPool:
    """Runs one callable per worker.

    CUDA workers each get a thread so their kernels overlap. Logical CPU
    workers run in order, which keeps CPU tests deterministic.
    """

    def __init__(self, n: int, threaded: bool) -> None:
        self.n = n
        self.pool = ThreadPoolExecutor(max_workers=n) if threaded and n > 1 else None

    def map(self, fn: Callable[..., Any], items: Sequence[tuple]) -> list[Any]:
        if self.pool is None:
            return [fn(*item) for item in items]
        futures = [self.pool.submit(fn, *item) for item in items]
        return [future.result() for future in futures]

    def shutdown(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True)


class EventLog:
    """Append-only JSON-lines event log, mirrored to stdout."""

    def __init__(self, path: Path | None = None, stream: TextIO | None = sys.stdout) -> None:
        self.path = path
        self.stream = stream
        self.started = time.time()
        self._handle = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = path.open("a", encoding="utf-8")

    def __call__(self, event: str, **fields: Any) -> dict[str, Any]:
        record = {"event": event, "t": round(time.time() - self.started, 2), **fields}
        line = json.dumps(record, default=_json_default)
        if self._handle is not None:
            self._handle.write(line + "\n")
            self._handle.flush()
        if self.stream is not None:
            print(line, file=self.stream, flush=True)
        return record

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def _json_default(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, (torch.device, torch.dtype, Path)):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


class Timer:
    """Accumulates wall-clock seconds per named phase."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}

    @contextlib.contextmanager
    def __call__(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - start

    def add(self, name: str, value: float) -> None:
        self.seconds[name] = self.seconds.get(name, 0.0) + value

    def rounded(self) -> dict[str, float]:
        return {key: round(value, 3) for key, value in self.seconds.items()}


DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


def parse_dtype(value: str | torch.dtype | None) -> torch.dtype | None:
    if value is None or isinstance(value, torch.dtype):
        return value
    try:
        return DTYPES[value.lower()]
    except KeyError as error:
        raise ValueError(f"unknown dtype {value!r}; use one of {sorted(DTYPES)}") from error


def gib(n_bytes: float) -> float:
    return round(n_bytes / 2**30, 2)


def auto_model_class(hf_config: Any) -> Any:
    """The transformers auto class that builds ``hf_config``'s full model.

    Most decoders register under ``AutoModelForCausalLM``; multimodal
    checkpoints whose text decoder FuSE trains (GLM-5 Next) register only
    under ``AutoModelForImageTextToText``.
    """
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    if hf_config.model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES or getattr(hf_config, "auto_map", None):
        return AutoModelForCausalLM
    return AutoModelForImageTextToText
