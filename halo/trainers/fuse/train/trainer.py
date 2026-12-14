"""The SFT training loop: load, train, evaluate, checkpoint, export."""

from __future__ import annotations

import importlib.util
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from ..adapters import adapter_for
from ..config import RunConfig
from ..data import Batcher, GRPOBatcher, load_examples, load_grpo_examples
from ..engine import EngineOptions, ReferenceSnapshot, StreamEngine
from ..optim import Schedule, ShardedAdafactor
from ..utils import EventLog, auto_model_class, parse_dtype
from ..weights import HostStore
from ..weights.export import export_hf
from .checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint


def resolve_devices(spec: Any) -> list[torch.device]:
    if spec in (None, "auto"):
        if torch.cuda.is_available():
            return [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        return [torch.device("cpu")]
    if isinstance(spec, int):
        return [torch.device(f"cuda:{i}") for i in range(spec)]
    if isinstance(spec, str):
        spec = [part.strip() for part in spec.split(",")]
    return [torch.device(item) for item in spec]


def load_model(config: RunConfig):
    from transformers import AutoConfig, AutoTokenizer

    model_cfg = config.model
    tokenizer = AutoTokenizer.from_pretrained(model_cfg.tokenizer or model_cfg.path,
                                              trust_remote_code=model_cfg.trust_remote_code)
    kwargs: dict[str, Any] = {"dtype": parse_dtype(model_cfg.dtype),
                              "trust_remote_code": model_cfg.trust_remote_code,
                              "low_cpu_mem_usage": True}
    if model_cfg.attn_implementation:
        kwargs["attn_implementation"] = model_cfg.attn_implementation
    if model_cfg.device_map:
        if model_cfg.device_map != "cpu" or importlib.util.find_spec("accelerate") is not None:
            kwargs["device_map"] = model_cfg.device_map
    hf_config = AutoConfig.from_pretrained(model_cfg.path,
                                           trust_remote_code=model_cfg.trust_remote_code)
    model = auto_model_class(hf_config).from_pretrained(model_cfg.path, **kwargs)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model


@dataclass
class Session:
    config: RunConfig
    engine: StreamEngine
    tokenizer: Any
    batcher: Batcher | GRPOBatcher
    eval_chunks: list
    log: EventLog
    output_dir: Path
    step: int = 0
    tokens_seen: int = 0
    ref_snapshot: ReferenceSnapshot | None = None

    # ------------------------------------------------------------------ run
    def run(self) -> dict[str, Any]:
        train = self.config.train
        schedule = Schedule(lr=train.lr, warmup_steps=train.warmup_steps,
                            total_steps=train.steps, kind=train.schedule,
                            min_ratio=train.min_lr_ratio)
        n_chunks = train.chunks_per_step or self.engine.n
        if n_chunks % self.engine.n:
            raise ValueError(f"train.chunks_per_step={n_chunks} is not a multiple of "
                             f"{self.engine.n} workers")
        started = time.time()
        budget = train.budget_minutes * 60 if train.budget_minutes else None
        last_record: dict[str, Any] = {}
        loop_choices_env = os.environ.get("FUSE_LOOP_PASSES_CHOICES", "").strip()
        loop_choices = [int(x) for x in loop_choices_env.split(",") if x.strip()] if loop_choices_env else []
        orig_loop_passes = getattr(self.engine.adapter, "loop_passes", None)
        if self.eval_chunks and self.step == 0:
            self._evaluate()
        try:
            while self.step < train.steps:
                if budget is not None and time.time() - started > budget:
                    self.log("budget_reached", step=self.step, minutes=round((time.time() - started) / 60, 1))
                    break
                cur_loop_passes: int | None = None
                if loop_choices:
                    cur_loop_passes = loop_choices[self.step % len(loop_choices)]
                    self.engine.set_loop_passes(cur_loop_passes)
                self.engine.set_lr(schedule(self.step))
                real, slots = self.batcher.real_tokens, self.batcher.slot_tokens
                if train.mode == "sft":
                    assert isinstance(self.batcher, Batcher)
                    chunks = self.batcher.take(n_chunks)
                    record = self.engine.step(chunks)
                else:
                    assert isinstance(self.batcher, GRPOBatcher)
                    chunks, advantages, old_lps, ref_lps = self.batcher.take(n_chunks)
                    record = self.engine.step_grpo(
                        chunks,
                        advantages,
                        old_logprobs=old_lps,
                        ref_logprobs=ref_lps,
                        ref_snapshot=self.ref_snapshot,
                        mode=train.mode,
                        clip_eps_low=train.clip_eps_low,
                        clip_eps_high=train.clip_eps_high,
                        kl_beta=train.kl_beta,
                    )
                if cur_loop_passes is not None:
                    record["loop_passes"] = cur_loop_passes
                record["pad_frac"] = round(
                    1 - (self.batcher.real_tokens - real) / max(1, self.batcher.slot_tokens - slots), 4)
                self.step += 1
                self.tokens_seen += record["supervised_tokens"]
                if train.usd_per_hour:
                    record["usd_per_m_tokens"] = round(
                        train.usd_per_hour / 3600 * record["seconds"] / record["supervised_tokens"] * 1e6, 3)
                record["epoch"] = self.batcher.state.epoch
                self.log("step", **record)
                last_record = record
                if train.eval_every and self.step % train.eval_every == 0 and self.eval_chunks:
                    self._evaluate()
                if train.save_every and self.step % train.save_every == 0:
                    self.save()
        except KeyboardInterrupt:
            self.log("interrupted", step=self.step)
            self.save()
            raise
        finally:
            if loop_choices and orig_loop_passes is not None:
                self.engine.set_loop_passes(orig_loop_passes)
        if self.eval_chunks and (not train.eval_every or self.step % train.eval_every):
            self._evaluate()
        self.save()
        result = {"steps": self.step, "tokens": self.tokens_seen,
                  "minutes": round((time.time() - started) / 60, 2), "last": last_record}
        if train.export_at_end:
            path = export_hf(self.engine, self.output_dir / "final",
                             dtype=parse_dtype(self.config.export.dtype),
                             shard_bytes=int(self.config.export.shard_gib * 2**30),
                             tokenizer=self.tokenizer)
            result["exported"] = str(path)
        self.log("done", **{k: v for k, v in result.items() if k != "last"})
        return result

    def _evaluate(self) -> dict[str, float]:
        started = time.perf_counter()
        result = self.engine.evaluate(self.eval_chunks)
        self.log("eval", step=self.step, seconds=round(time.perf_counter() - started, 2), **result)
        return result

    # ----------------------------------------------------------- checkpoint
    def trainer_state(self) -> dict[str, Any]:
        return {"step": self.step, "tokens_seen": self.tokens_seen,
                "batcher": self.batcher.state_dict()}

    def save(self) -> Path:
        root = self.output_dir / "checkpoints"
        target = root / f"step_{self.step:06d}"
        started = time.perf_counter()
        save_checkpoint(self.engine, target, self.trainer_state())
        latest = root / "latest"
        tmp_link = root / "latest.tmp"
        if tmp_link.is_symlink() or tmp_link.exists():
            tmp_link.unlink()
        os.symlink(target.name, tmp_link)
        os.replace(tmp_link, latest)
        keep = max(1, self.config.train.keep_checkpoints)
        steps = sorted(p for p in root.glob("step_*") if p.is_dir() and not p.name.endswith(".tmp"))
        for old in steps[:-keep]:
            shutil.rmtree(old, ignore_errors=True)
        self.log("checkpoint", step=self.step, path=str(target),
                 seconds=round(time.perf_counter() - started, 2))
        return target

    def resume(self) -> bool:
        path = latest_checkpoint(self.output_dir)
        if path is None:
            return False
        state = load_checkpoint(self.engine, path)
        self.step = int(state["step"])
        self.tokens_seen = int(state.get("tokens_seen", 0))
        self.batcher.load_state_dict(state["batcher"])
        self.log("resumed", step=self.step, path=str(path.resolve()))
        return True

    def close(self) -> None:
        if self.ref_snapshot is not None:
            self.ref_snapshot.release()
            self.ref_snapshot = None
        self.engine.close()
        self.log.close()


def build_session(config: RunConfig, *, model=None, tokenizer=None,
                  log: EventLog | None = None) -> Session:
    """Load everything a run needs. ``model``/``tokenizer`` may be passed in
    (tests, notebooks) instead of being loaded from ``config.model.path``."""
    output_dir = Path(config.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(config.to_dict(), sort_keys=False))
    log = log or EventLog(output_dir / "events.jsonl")
    random.seed(config.train.seed)
    torch.manual_seed(config.train.seed)

    devices = resolve_devices(config.engine.devices)
    log("start", devices=[str(d) for d in devices], model=config.model.path, mode=config.train.mode)
    if model is None or tokenizer is None:
        loaded_tokenizer, loaded_model = load_model(config)
        model = model or loaded_model
        tokenizer = tokenizer or loaded_tokenizer

    data = config.data
    pad_id = data.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("tokenizer has no pad or eos token; set data.pad_token_id")

    eval_examples = []
    if config.train.mode == "sft":
        examples, stats = load_examples(data.train, tokenizer, supervise=data.supervise,
                                        template_kwargs=data.template_kwargs, max_length=data.max_length)
        log("data", split="train", **stats)
        if data.eval:
            eval_examples, eval_stats = load_examples(data.eval, tokenizer, supervise=data.supervise,
                                                      template_kwargs=data.template_kwargs,
                                                      max_length=data.max_length,
                                                      limit=data.eval_max_examples)
            log("data", split="eval", **eval_stats)
        elif data.eval_holdout:
            rng = random.Random(config.train.seed)
            rng.shuffle(examples)
            eval_examples, examples = examples[: data.eval_holdout], examples[data.eval_holdout:]
            log("data", split="eval", holdout=len(eval_examples))
        batcher: Batcher | GRPOBatcher = Batcher(
            examples, chunk_tokens=data.chunk_tokens, buckets=data.buckets,
            pad_id=pad_id, seed=config.train.seed, pack=data.pack)
    else:
        grpo_examples, stats = load_grpo_examples(
            data.train, tokenizer, max_length=data.max_length,
            template_kwargs=data.template_kwargs,
            group_size=config.train.group_size or None)
        log("data", split="train", mode=config.train.mode, **stats)
        if data.eval:
            eval_examples, eval_stats = load_examples(data.eval, tokenizer, supervise=data.supervise,
                                                      template_kwargs=data.template_kwargs,
                                                      max_length=data.max_length,
                                                      limit=data.eval_max_examples)
            log("data", split="eval", **eval_stats)
        batcher = GRPOBatcher(
            grpo_examples, chunk_tokens=data.chunk_tokens, buckets=data.buckets,
            pad_id=pad_id, seed=config.train.seed, pack=data.pack)
    eval_chunks = Batcher(eval_examples, chunk_tokens=data.chunk_tokens, buckets=data.buckets,
                          pad_id=pad_id, shuffle=False).all_chunks() if eval_examples else []

    adapter = adapter_for(model, config.model.adapter)
    if data.pack and not adapter.supports_packing:
        raise ValueError(f"{type(adapter).__name__} does not support data.pack")
    pin = config.engine.pin_masters
    pin = devices[0].type == "cuda" if pin == "auto" else bool(pin)
    store = HostStore.build(adapter, master_dtype=parse_dtype(config.model.dtype), pin=pin,
                            free_source=True, log=log)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    train = config.train
    optimizer = ShardedAdafactor(lr=train.lr, weight_decay=train.weight_decay,
                                 update_clip=train.update_clip,
                                 stochastic_rounding=train.stochastic_rounding,
                                 use_triton=config.engine.use_triton)
    options = EngineOptions(compute_dtype=parse_dtype(config.engine.compute_dtype),
                            train_io=train.train_io, clip_norm=train.clip_norm,
                            capture=config.engine.capture, overlap=config.engine.overlap,
                            exchange=config.engine.exchange,
                            head_chunk_tokens=config.engine.head_chunk_tokens,
                            expert_parallel=config.engine.expert_parallel,
                            loop_grad_dtype=(parse_dtype(config.engine.loop_grad_dtype)
                                             if config.engine.loop_grad_dtype else None),
                            loop_grad_device=config.engine.loop_grad_device,
                            compile_layers=config.engine.compile_layers,
                            resident_layers=config.engine.resident_layers,
                            fast_kernels=config.engine.fast_kernels,
                            gpu_vram_budget_gib=config.engine.gpu_vram_budget_gib,
                            auto_pin_layers=config.engine.auto_pin_layers,
                            pin_non_expert=config.engine.pin_non_expert,
                            sparse_expert_backward=config.engine.sparse_expert_backward,
                            weight_stream=config.engine.weight_stream)
    engine = StreamEngine(adapter, store, devices, optimizer, options)
    ref_snapshot = None
    if train.mode in ("grpo", "cispo") and train.kl_beta > 0.0:
        assert isinstance(batcher, GRPOBatcher)
        if not batcher.has_ref_logprobs:
            ref_snapshot = engine.snapshot_reference(pin=pin)
            log("ref_snapshot", masters_gib=round(ref_snapshot.store.nbytes() / 2**30, 3))
    log("engine", adapter=type(adapter).__name__, layers=len(store), workers=engine.n,
        expert_parallel=engine.ep is not None,
        layer_types=len(set(engine.kinds)), masters_gib=round(store.nbytes() / 2**30, 3),
        io_trained=list(engine.io_masters), grouped_mm=engine.grouped_mm)
    session = Session(config, engine, tokenizer, batcher, eval_chunks, log, output_dir,
                      ref_snapshot=ref_snapshot)
    if train.resume:
        session.resume()
    return session


def train(config: RunConfig) -> dict[str, Any]:
    session = build_session(config)
    try:
        return session.run()
    finally:
        session.close()
