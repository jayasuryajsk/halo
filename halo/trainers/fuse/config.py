"""Run configuration: one YAML file, validated into dataclasses.

Every field has a default except the model path and training data. Values can
be overridden from the command line with ``--set section.field=value``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    path: str = ""
    adapter: str | None = None
    #: Dtype the checkpoint is loaded in and masters are kept in.
    dtype: str = "bfloat16"
    #: "cpu" loads straight into host RAM (BF16 checkpoints). "auto" places the
    #: checkpoint on the GPUs first, which FP8 checkpoints need for dequantising.
    device_map: str = "cpu"
    attn_implementation: str | None = "sdpa"
    trust_remote_code: bool = False
    tokenizer: str | None = None


@dataclass
class DataConfig:
    train: str = ""
    eval: str | None = None
    #: Hold out this many training examples for evaluation when ``eval`` is unset.
    eval_holdout: int = 0
    eval_max_examples: int | None = 512
    supervise: str = "last"
    max_length: int = 4096
    chunk_tokens: int = 16384
    buckets: list[int] = field(default_factory=lambda: [512, 1024, 2048, 4096])
    template_kwargs: dict[str, Any] = field(default_factory=dict)
    pad_token_id: int | None = None
    #: Pack several examples per row (attention stays within each example).
    #: Cuts padding; needs an adapter with packing support (not GLM-5 Next).
    pack: bool = False


@dataclass
class TrainConfig:
    output_dir: str = "runs/fuse"
    #: Training objective: "sft", "grpo", or "cispo".
    mode: str = "sft"
    steps: int = 100
    chunks_per_step: int = 0  # 0 = one chunk per worker
    lr: float = 1e-5
    schedule: str = "constant"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.0
    clip_norm: float = 1.0
    update_clip: float = 1.0
    stochastic_rounding: bool = True
    train_io: bool = True
    #: GRPO / CISPO policy-gradient hyperparameters (ignored when mode == "sft").
    clip_eps_low: float = 0.2
    clip_eps_high: float = 0.2
    kl_beta: float = 0.0
    group_size: int = 0  # 0 = use all completions in each JSONL rollout group
    eval_every: int = 0
    save_every: int = 0
    keep_checkpoints: int = 1
    resume: bool = True
    budget_minutes: float | None = None
    seed: int = 0
    #: For cost reporting only.
    usd_per_hour: float | None = None
    export_at_end: bool = True


@dataclass
class EngineConfig:
    devices: Any = "auto"
    exchange: str = "fp8"
    overlap: bool = True
    capture: str = "auto"
    head_chunk_tokens: int = 4096
    pin_masters: Any = "auto"
    compute_dtype: str = "bfloat16"
    use_triton: bool = True
    #: Each GPU keeps a fixed share of every MoE layer's experts; tokens move
    #: to them (one worker per GPU). Exact: trains like data parallel.
    expert_parallel: bool = False
    loop_grad_dtype: str | None = None
    loop_grad_device: str = "auto"
    compile_layers: bool = False
    resident_layers: str = "none"
    fast_kernels: bool = True
    #: Explicit per-GPU VRAM budget in GiB for automatic visit-count layer pinning
    #: (``None`` auto-detects free CUDA VRAM when ``resident_layers="auto"``).
    gpu_vram_budget_gib: float | None = None
    #: Pin highest-visit layers into remaining GPU VRAM (equivalent to ``resident_layers="auto"``).
    auto_pin_layers: bool = False
    #: Split-layer streaming: pin non-expert tensors (attention, norms, router) on GPU
    #: and stream only routed MoE expert stacks through the 2-slot buffer.
    pin_non_expert: bool = False
    #: Track active routed experts during forward and skip streaming/updating inactive experts.
    sparse_expert_backward: bool = False
    #: Weight H2D streaming format for routed MoE experts: ``"bf16"`` or ``"fp8"``.
    weight_stream: str = "bf16"


@dataclass
class ExportConfig:
    dtype: str = "bfloat16"
    shard_gib: float = 5.0


@dataclass
class RunConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    export: ExportConfig = field(default_factory=ExportConfig)

    def validate(self) -> None:
        if not self.model.path:
            raise ValueError("model.path is required")
        if not self.data.train:
            raise ValueError("data.train is required")
        if self.data.supervise not in ("last", "all"):
            raise ValueError("data.supervise must be 'last' or 'all'")
        if self.train.mode not in ("sft", "grpo", "cispo"):
            raise ValueError("train.mode must be 'sft', 'grpo', or 'cispo'")
        if self.train.clip_eps_low < 0 or self.train.clip_eps_high < 0:
            raise ValueError("train.clip_eps_low and train.clip_eps_high must be >= 0")
        if self.train.kl_beta < 0:
            raise ValueError("train.kl_beta must be >= 0")
        if self.train.group_size < 0:
            raise ValueError("train.group_size must be >= 0")
        if self.train.schedule not in ("constant", "cosine", "linear"):
            raise ValueError("train.schedule must be constant, cosine or linear")
        if self.engine.exchange not in ("direct", "fp8"):
            raise ValueError("engine.exchange must be 'direct' or 'fp8'")
        if self.engine.weight_stream not in ("bf16", "fp8"):
            raise ValueError("engine.weight_stream must be 'bf16' or 'fp8'")
        if self.engine.gpu_vram_budget_gib is not None and self.engine.gpu_vram_budget_gib <= 0:
            raise ValueError("engine.gpu_vram_budget_gib must be > 0")
        if self.data.max_length > max(self.data.buckets):
            raise ValueError("data.max_length exceeds the largest bucket")
        if self.data.chunk_tokens < max(self.data.buckets):
            raise ValueError("data.chunk_tokens must be at least the largest bucket")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


_SECTIONS = {"model": ModelConfig, "data": DataConfig, "train": TrainConfig,
             "engine": EngineConfig, "export": ExportConfig}


def _build(section: str, values: dict[str, Any] | None):
    cls = _SECTIONS[section]
    values = values or {}
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown {section} field(s): {', '.join(sorted(unknown))}")
    return cls(**values)


def from_dict(raw: dict[str, Any]) -> RunConfig:
    unknown = set(raw) - set(_SECTIONS)
    if unknown:
        raise ValueError(f"unknown config section(s): {', '.join(sorted(unknown))}")
    config = RunConfig(**{name: _build(name, raw.get(name)) for name in _SECTIONS})
    config.validate()
    return config


def apply_overrides(raw: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like section.field=value")
        dotted, value = item.split("=", 1)
        parts = dotted.split(".")
        if len(parts) != 2:
            raise ValueError(f"override {item!r} must name section.field")
        section, name = parts
        raw.setdefault(section, {})[name] = yaml.safe_load(value)
    return raw


def load(path: str | Path, overrides: list[str] | None = None) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return from_dict(apply_overrides(raw, overrides or []))
