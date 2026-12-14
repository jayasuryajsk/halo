"""The streaming training engine.

One optimizer step over ``chunks`` (each a ``(input_ids, labels)`` pair of
shape ``[rows, width]``, labels ``-100`` where unsupervised):

1. **Forward, layer-major.** Chunks are split across workers (data
   parallel). Every worker streams each layer's masters from host RAM into one
   of its two slots while the previous layer computes, runs its chunks through
   it without autograd, and keeps each layer's input (the *anchor*).
2. **Head.** Cross-entropy on the supervised tokens gives the gradient of the
   last hidden state, plus gradients for the output head and final norm.
3. **Replay, top-down.** For each layer every worker recomputes the layer from
   its anchors with autograd and back-propagates, producing the input gradient
   for the layer below and the layer's parameter gradients.
4. **Exchange and update.** Each gradient piece is summed onto its owner
   (:mod:`fuse.comm`), clipped by the layer's global norm, passed through
   sharded Adafactor and written back into the host master. With ``overlap``
   the update of layer ``L`` runs while layer ``L-1`` replays.
5. **IO update.** Embedding, final norm and head are updated from their
   gradients and copied to every worker.

Correctness contract (enforced by the test suite): with FP32 masters and the
same optimizer, the result equals ordinary full-batch training up to
floating-point summation order.
"""

from __future__ import annotations

import math
import os
import resource
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from ..adapters.base import ChunkContext, ModelAdapter, Replica, ScheduleStep
from ..comm import Exchange, make_exchange
from ..optim import rsi_kernels
from ..optim.adafactor import ShardedAdafactor
from ..utils import Timer, WorkerPool, device_ctx, stream_ctx, synchronize, unique_devices
from ..weights.store import HostStore
from .arena import HostArena
from .expert_parallel import ExpertParallel, expert_ranges, find_expert_modules
from .slots import Slot, build_slot, load_layer, routed_expert_param_names, wait_loaded


@dataclass
class MultimodalInput:
    """Visual / external embeddings injected at layer 0 before anchor capture.

    Supports three input forms:
    1. Pre-projected visual token embeddings ``image_embeds`` (``[N_img, H]`` or
       ``[B, S, H]``) scattered into positions where ``input_ids == image_token_id``
       (or where ``image_mask`` is True).
    2. Full-sequence ``inputs_embeds`` (``[B, S, H]``) with optional ``image_mask``
       (``[B, S]`` bool; if omitted, all positions are treated as frozen external
       embeddings).
    3. Raw vision inputs ``pixel_values`` + ``image_grid_thw``, encoded once per
       chunk via the frozen vision tower under ``torch.no_grad()``.
    """

    image_embeds: torch.Tensor | None = None
    image_mask: torch.Tensor | None = None
    image_token_id: int | None = None
    inputs_embeds: torch.Tensor | None = None
    pixel_values: torch.Tensor | None = None
    image_grid_thw: torch.Tensor | None = None
    vision_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class MultimodalChunk:
    """Typed chunk container supporting optional packed ``position_ids`` and multimodal inputs."""

    input_ids: torch.Tensor
    labels: torch.Tensor
    position_ids: torch.Tensor | None = None
    multimodal: MultimodalInput | None = None


@dataclass
class ReferenceSnapshot:
    """Frozen host-RAM snapshot of decoder layer masters and IO masters for KL penalty."""

    store: HostStore
    io_masters: dict[str, torch.Tensor]

    def release(self) -> None:
        self.store.release()
        self.io_masters.clear()


#: ``(input_ids, labels)``, ``(input_ids, labels, position_ids)``,
#: ``(input_ids, labels, position_ids | None, MultimodalInput)``, or :class:`MultimodalChunk`.
Chunk = tuple[Any, ...] | MultimodalChunk
Piece = tuple[str, int, slice | None]


def _unpack_chunk(
    chunk: Chunk,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, MultimodalInput | None]:
    if isinstance(chunk, MultimodalChunk):
        return chunk.input_ids, chunk.labels, chunk.position_ids, chunk.multimodal
    if len(chunk) == 2:
        return chunk[0], chunk[1], None, None
    if len(chunk) == 3:
        if isinstance(chunk[2], MultimodalInput):
            return chunk[0], chunk[1], None, chunk[2]
        return chunk[0], chunk[1], chunk[2], None
    if len(chunk) == 4:
        return chunk[0], chunk[1], chunk[2], chunk[3]
    raise ValueError(f"unsupported chunk of length {len(chunk)}")


def grpo_loss_and_grad(
    logits: torch.Tensor,
    targets: torch.Tensor,
    advantages: torch.Tensor,
    *,
    old_logprobs: torch.Tensor | None = None,
    ref_logprobs: torch.Tensor | None = None,
    mode: str = "grpo",
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.2,
    kl_beta: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Exact GRPO / CISPO + Schulman k3 KL loss and analytical gradient w.r.t. logits.

    ``logits`` has shape ``[N, V]`` (already softcapped if the model uses logit softcapping).
    Returns ``(loss_sum, grad_logits, stats)`` where ``grad_logits`` has shape ``[N, V]``.
    """
    if mode not in ("grpo", "cispo"):
        raise ValueError(f"unknown policy gradient mode {mode!r}; expected 'grpo' or 'cispo'")
    logits_f = logits.float()
    n = logits_f.shape[0]
    device = logits_f.device
    if n == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return zero, torch.empty_like(logits_f), {
            "pg_loss_sum": zero, "kl_sum": zero, "entropy_sum": zero,
            "clip_count": zero, "ratio_sum": zero, "ratio_max": zero,
        }

    log_probs = F.log_softmax(logits_f, dim=-1)
    probs = log_probs.exp()
    row_idx = torch.arange(n, device=device)
    t = targets.to(device=device, dtype=torch.long)
    log_pi = log_probs[row_idx, t]
    adv = advantages.to(device=device, dtype=torch.float32)

    lo = 1.0 - float(clip_eps_low)
    hi = 1.0 + float(clip_eps_high)
    if old_logprobs is None:
        ratio = torch.ones_like(log_pi)
    else:
        old_lp = old_logprobs.to(device=device, dtype=torch.float32)
        ratio = torch.exp(log_pi - old_lp)
    ratio_clipped = ratio.clamp(lo, hi)

    if mode == "grpo":
        surr1 = ratio * adv
        surr2 = ratio_clipped * adv
        pg_loss = -torch.minimum(surr1, surr2)
        is_clipped = ((adv > 0.0) & (ratio > hi)) | ((adv < 0.0) & (ratio < lo))
        pg_coeff = torch.where(is_clipped, torch.zeros_like(ratio), ratio * adv)
    else:  # cispo
        pg_loss = -(ratio_clipped * adv * log_pi)
        is_clipped = (ratio < lo) | (ratio > hi)
        pg_coeff = ratio_clipped * adv

    beta = float(kl_beta)
    if beta > 0.0:
        if ref_logprobs is None:
            raise ValueError("kl_beta > 0 requires ref_logprobs")
        ref_lp = ref_logprobs.to(device=device, dtype=torch.float32)
        log_ratio = ref_lp - log_pi
        exp_log_ratio = torch.exp(log_ratio)
        kl = exp_log_ratio - log_ratio - 1.0
        kl_coeff = beta * (exp_log_ratio - 1.0)
    else:
        kl = torch.zeros_like(log_pi)
        kl_coeff = torch.zeros_like(log_pi)

    total_loss_sum = (pg_loss + beta * kl).sum()
    ent_sum = -(probs * log_probs).sum()
    coeff = pg_coeff + kl_coeff

    # d(loss_i)/d(z_{i,v}) = (-d(loss_i)/d(log_pi_i)) * (p_{i,v} - 1[v == t_i])
    grad_logits = probs
    grad_logits[row_idx, t] -= 1.0
    grad_logits.mul_(coeff.unsqueeze(-1))

    stats = {
        "pg_loss_sum": pg_loss.sum(),
        "kl_sum": kl.sum(),
        "entropy_sum": ent_sum,
        "clip_count": is_clipped.to(torch.float32).sum(),
        "ratio_sum": ratio.sum(),
        "ratio_max": ratio.max(),
    }
    return total_loss_sum, grad_logits, stats


@dataclass
class TopKTargets:
    """Compressed teacher distribution per supervised token: Top-K + 1 tail ('other') bucket."""

    indices: torch.Tensor
    probs: torch.Tensor
    tail_prob: torch.Tensor
    weights: torch.Tensor | None = None
    blind_mask: torch.Tensor | None = None
    blind_guard_k: int = 16


def _is_router_param(name: str) -> bool:
    return (
        "mlp.gate." in name
        or name.endswith("mlp.gate.weight")
        or ".router." in name
        or "e_score_correction_bias" in name
    )


def topk_tail_kl_loss_and_grad(
    logits: torch.Tensor,
    tk_idx: torch.Tensor,
    tk_prob: torch.Tensor,
    p_tail: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    blind_mask: torch.Tensor | None = None,
    blind_guard_k: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int]:
    """Exact Forward-KL on Top-K + 1 'other' tail bucket and analytical gradient wrt logits.

    Returns ``(loss_sum, grad_logits, entropy_sum, eff_weight_sum, leakage_masked_count)``.
    """
    logits_f = logits.float()
    s_logp = F.log_softmax(logits_f, dim=-1)
    s_probs = s_logp.exp()
    idx_l = tk_idx.long()
    p_k = tk_prob.float()
    p_tail_c = p_tail.float().clamp_min(0.0)

    s_probs_k = s_probs.gather(-1, idx_l)
    s_logp_k = s_logp.gather(-1, idx_l)
    q_tail = (1.0 - s_probs_k.sum(dim=-1)).clamp_min(1e-7)

    kl_k = (p_k * (p_k.clamp_min(1e-12).log() - s_logp_k)).sum(dim=-1)
    kl_tail = torch.where(
        p_tail_c > 1e-12,
        p_tail_c * (p_tail_c.clamp_min(1e-12).log() - q_tail.log()),
        torch.zeros_like(p_tail_c),
    )
    kl = kl_k + kl_tail

    eff_w = torch.ones(logits_f.shape[0], dtype=torch.float32, device=logits_f.device)
    if weights is not None:
        eff_w = eff_w * weights.to(device=logits_f.device, dtype=torch.float32)

    leakage_masked = 0
    if blind_mask is not None:
        bm = blind_mask.to(device=logits_f.device, dtype=torch.bool)
        if bm.any():
            teacher_top1 = idx_l[:, 0]
            k_chk = min(int(blind_guard_k), logits_f.shape[-1])
            stud_topk = torch.topk(logits_f, k=k_chk, dim=-1).indices
            in_stud_topk = (stud_topk == teacher_top1.unsqueeze(-1)).any(dim=-1)
            allow = (~bm) | in_stud_topk
            leakage_masked = int((bm & ~in_stud_topk).sum())
            eff_w = eff_w * allow.to(eff_w.dtype)

    ent = -(s_probs * s_logp).sum(dim=-1)
    loss_sum = (kl * eff_w).sum()
    ent_sum = (ent * eff_w).sum()
    eff_w_sum = float(eff_w.sum())

    # Exact d(KL_topk_tail)/d(logits):
    #   for v not in TopK: q_v * (1 - p_tail / q_tail)
    #   for v in TopK:     q_v - p_v
    tail_factor = 1.0 - (p_tail_c / q_tail)
    grad = s_probs * tail_factor.unsqueeze(-1)
    grad.scatter_(1, idx_l, s_probs_k - p_k)
    grad.mul_(eff_w.unsqueeze(-1))
    return loss_sum, grad, ent_sum, eff_w_sum, leakage_masked


def _balance_indices(chunks: list[Chunk], n: int, *, equal_counts: bool = False) -> list[list[int]]:
    order = sorted(range(len(chunks)), key=lambda i: (-_unpack_chunk(chunks[i])[0].numel(), i))
    assign: list[list[int]] = [[] for _ in range(n)]
    if equal_counts:
        for rank, i in enumerate(order):
            lap, pos = divmod(rank, n)
            assign[pos if lap % 2 == 0 else n - 1 - pos].append(i)
        return assign
    loads = [0] * n
    for i in order:
        d = min(range(n), key=lambda w: (loads[w], w))
        assign[d].append(i)
        loads[d] += _unpack_chunk(chunks[i])[0].numel()
    return assign


def balance_equal_counts(chunks: list[Chunk], n: int) -> list[list[Chunk]]:
    """Like :func:`balance_chunks` but every worker gets the same number of
    chunks (expert parallelism needs matching rounds): largest first, dealt
    in snake order. ``len(chunks)`` must be a multiple of ``n``."""
    return [[chunks[i] for i in bucket] for bucket in _balance_indices(chunks, n, equal_counts=True)]


def balance_chunks(chunks: list[Chunk], n: int) -> list[list[Chunk]]:
    """Split chunks across ``n`` workers so each gets about the same number of
    tokens (longest-first greedy). Bucketed chunks vary in size (partial chunks
    at epoch end, packed rows), and every layer waits for the slowest worker.
    Deterministic: ties go to the lowest worker index."""
    return [[chunks[i] for i in bucket] for bucket in _balance_indices(chunks, n, equal_counts=False)]


def select_pinned_layers(
    layer_bytes: list[int],
    visit_count: dict[int, int],
    *,
    available_bytes: int,
    loop_grad_bytes: list[int] | None = None,
    pre_pinned: set[int] | None = None,
) -> list[int]:
    """Select which decoder layers to pin on GPU within ``available_bytes``.

    Prioritises layers by execution-schedule ``visit_count`` descending (so
    looped layers visited 6x/step pin before outer layers visited 2x/step),
    tie-breaking by smallest layer first and middle-of-network first.
    For looped layers (``visit_count > 1``), reserves both weight and
    ``loop_grad_bytes`` so deferred loop gradients stay on GPU and never
    allocate host RAM.
    """
    n = len(layer_bytes)
    already = set(pre_pinned or ())
    mid = (n - 1) / 2.0
    order = sorted(
        (i for i in range(n) if i not in already),
        key=lambda i: (-visit_count.get(i, 1), layer_bytes[i], abs(i - mid), i),
    )
    chosen: list[int] = []
    used = 0
    for i in order:
        cost = layer_bytes[i] + (
            loop_grad_bytes[i] if loop_grad_bytes is not None and visit_count.get(i, 1) > 1 else 0
        )
        if used + cost <= available_bytes:
            chosen.append(i)
            used += cost
    return sorted(chosen)


@dataclass
class EngineOptions:
    compute_dtype: torch.dtype = torch.bfloat16
    train_io: bool = True
    clip_norm: float = 1.0
    #: "host" keeps anchors in (pinned) host RAM, "device" on the GPU.
    capture: str = "auto"
    #: Run each layer's exchange+update concurrently with the next replay.
    overlap: bool = True
    exchange: str = "direct"
    head_chunk_tokens: int = 4096
    #: Gradients at least this large accumulate in their own dtype (BF16)
    #: rather than FP32, to bound replay memory on huge expert stacks.
    fp32_accum_max_numel: int = 1 << 26
    #: Each worker keeps a fixed share of every MoE layer's routed experts and
    #: tokens are exchanged instead (see :mod:`fuse.engine.expert_parallel`).
    expert_parallel: bool = False
    #: Dtype for host-side gradient accumulators of shared (looped) layers.
    #: ``None`` keeps FP32 when ``compute_dtype`` is FP32, else BF16.
    loop_grad_dtype: torch.dtype | None = None
    #: Where to store intermediate gradient accumulators of shared (looped) layers:
    #: ``"auto"`` (GPU when VRAM has headroom, else CPU), ``"cuda"``, or ``"cpu"``.
    loop_grad_device: str = "auto"
    #: Compile each workspace layer template with ``torch.compile`` for fused elementwise kernels.
    compile_layers: bool = False
    #: Keep high-visit (looped) layers permanently resident in GPU VRAM to eliminate
    #: repeated PCIe streaming: ``"none"``, ``"loop"``, or ``"auto"``.
    resident_layers: str = "none"
    #: Explicit per-GPU VRAM budget in GiB for auto visit-count layer pinning
    #: (``None`` queries free CUDA VRAM automatically).
    gpu_vram_budget_gib: float | None = None
    #: Alias for ``resident_layers="auto"``: pin highest-visit layers inside GPU VRAM budget.
    auto_pin_layers: bool = False
    #: Split-layer streaming: pin every layer's non-expert tensors (attention, norms,
    #: routers) on GPU and stream only routed MoE expert stacks through the 2-slot buffer.
    pin_non_expert: bool = False
    #: Track active routed experts during forward and skip streaming, updating, and
    #: writing back completely unrouted experts during backward replay.
    sparse_expert_backward: bool = False
    #: H2D weight streaming format for routed MoE experts: ``"bf16"`` or ``"fp8"``.
    weight_stream: str = "bf16"
    #: Enable adapter-specific fast GPU kernels (e.g. Triton FlashAttention + grouped_mm).
    fast_kernels: bool = True
    #: Freeze MoE router parameters (e.g. ``mlp.gate.weight``) to prevent routing collapse.
    freeze_routers: bool = False
    #: Freeze routed expert weights inside shared (looped) layers only (eliminates 24 GiB
    #: deferred loop-grad spill on 52 GiB RAM VMs while still training all non-looped experts
    #: and all looped-core attention / BlockAttnRes / message_input parameters).
    freeze_loop_experts: bool = False
    #: Learning-rate multiplier for shared (looped) physical layers (e.g. 0.33 for 3-pass loop).
    loop_lr_scale: float = 1.0


@dataclass
class ChunkState:
    input_ids: torch.Tensor
    labels: torch.Tensor
    context: ChunkContext
    tensors: tuple[torch.Tensor, ...] | None
    position_ids: torch.Tensor | None = None
    visual_mask: torch.Tensor | None = None
    carry: Any = None
    anchors: list[tuple[torch.Tensor, ...] | None] = field(default_factory=list)
    retained: list[tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None] = field(default_factory=list)
    carries: list[Any] = field(default_factory=list)
    upstream: tuple[torch.Tensor | None, ...] | None = None


class StreamEngine:
    def __init__(self, adapter: ModelAdapter, store: HostStore, devices: list[torch.device],
                 optimizer: ShardedAdafactor, options: EngineOptions | None = None) -> None:
        self.adapter = adapter
        self.store = store
        self.devices = [torch.device(d) for d in devices]
        self.n = len(self.devices)
        self.optimizer = optimizer
        self.options = options or EngineOptions()
        if self.options.weight_stream not in ("bf16", "fp8"):
            raise ValueError(
                f"unknown weight_stream {self.options.weight_stream!r}; expected 'bf16' or 'fp8'"
            )
        self.is_cuda = self.devices[0].type == "cuda"
        if any(d.type != self.devices[0].type for d in self.devices):
            raise ValueError("all workers must use the same device type")
        capture = self.options.capture
        self.capture = ("host" if self.is_cuda else "device") if capture == "auto" else capture
        self.step_index = 0
        self.lr = optimizer.lr
        self._transfer_lock = threading.Lock()
        self._step_transfer = {"h2d_bytes": 0, "d2h_bytes": 0, "dma_calls": 0}

        n_layers = adapter.num_layers()
        if len(store) != n_layers:
            raise ValueError(f"store has {len(store)} layers, model has {n_layers}")
        self.schedule: list[ScheduleStep] = adapter.execution_schedule()
        if not self.schedule:
            raise ValueError("adapter returned an empty execution schedule")
        self.visit_count: dict[int, int] = {}
        self.first_step: dict[int, int] = {}
        for step_idx, spec in enumerate(self.schedule):
            self.visit_count[spec.layer] = self.visit_count.get(spec.layer, 0) + 1
            self.first_step.setdefault(spec.layer, step_idx)
        self._deferred_grads: dict[int, list[dict[tuple[str, int | None, int | None], torch.Tensor]]] = {}
        self.loop_grads_on_cuda: bool = self._resolve_loop_grad_device()
        self.kinds = [adapter.layer_signature(i) for i in range(n_layers)]
        self.resident_modules: dict[int, torch.nn.Module] = {}
        self.resident_compiled: dict[int, Any] = {}
        self.pinned_non_expert_params: list[dict[int, dict[str, torch.nn.Parameter]]] = [
            {} for _ in range(self.n)
        ]
        self.pinned_non_expert_buffers: list[dict[int, dict[str, torch.Tensor]]] = [
            {} for _ in range(self.n)
        ]
        self._step_active_experts: list[dict[int, set[int]]] = [{} for _ in range(self.n)]
        self._layer_active_experts: dict[int, torch.Tensor] = {}
        self._tracking_step: list[int | None] = [None] * self.n
        self._step_slot: dict[int, int] = {}
        self._stream_steps: list[int] = []
        self._stream_pos: dict[int, int] = {}
        representatives: dict[str, int] = {}
        for index, kind in enumerate(self.kinds):
            representatives.setdefault(kind, index)
        self.representatives = representatives
        self._expert_keys: dict[str, set[str]] = {
            kind: routed_expert_param_names(adapter.new_layer(idx))
            for kind, idx in representatives.items()
        }
        self.ep: ExpertParallel | None = None
        if self.options.expert_parallel:
            if self.is_cuda and len(unique_devices(self.devices)) != self.n:
                raise ValueError("expert parallelism needs one worker per GPU")
            self.ep = ExpertParallel(self.devices)
        self.slots: list[list[Slot]] = [
            [
                build_slot(
                    adapter,
                    store,
                    representatives,
                    device,
                    expert_worker=d if self.ep is not None else None,
                    n_workers=self.n,
                    kinds=self.kinds,
                    pin_non_expert=self.options.pin_non_expert,
                    weight_stream=self.options.weight_stream,
                )
                for _ in range(2)
            ]
            for d, device in enumerate(self.devices)
        ]
        #: Per kind: names of routed-expert stacks each worker holds only in part.
        self.sharded: dict[str, set[str]] = {kind: set(self.slots[0][0].rows[kind])
                                             for kind in representatives}
        if self.ep is not None:
            for d in range(self.n):
                for slot in self.slots[d]:
                    for module in slot.modules.values():
                        self.ep.attach(module, d)
        self.replicas: list[Replica] = [
            adapter.make_replica(device, self.options.compute_dtype) for device in self.devices]
        self.arenas = [HostArena(pin=self.is_cuda) for _ in self.devices]
        self.copy_streams = [torch.cuda.Stream(device=d) if self.is_cuda else None for d in self.devices]
        self.update_streams = [torch.cuda.Stream(device=d) if self.is_cuda else None for d in self.devices]
        self.exchange: Exchange = make_exchange(self.options.exchange, self.devices)
        self.pool = WorkerPool(self.n, threaded=self.is_cuda or self.ep is not None)
        self.update_pool = WorkerPool(self.n, threaded=self.is_cuda)
        self.driver = ThreadPoolExecutor(max_workers=1)
        self._plans: dict[str, list[Piece]] = {}

        # IO masters: FP32 copies on the first worker's device.
        self.io_device = self.devices[0]
        self.io_masters: dict[str, torch.Tensor] = {}
        if self.options.train_io:
            for name, parameter in adapter.io_parameters():
                self.io_masters[name] = parameter.detach().to(
                    device=self.io_device, dtype=torch.float32, copy=True)
        #: Which MoE grouped-GEMM path is in use (see ``_guard_grouped_mm``).
        self.grouped_mm = "n/a"
        if self.is_cuda:
            self.grouped_mm = _guard_grouped_mm(self.devices[0])
        adapter.on_engine_start(self)
        self._init_resident_layers()
        self._v3_fast = bool(
            self.is_cuda and self.options.fast_kernels and rsi_kernels.rsi_version() >= 3
        )
        if self._v3_fast and self.options.capture == "auto":
            free_bytes, _ = torch.cuda.mem_get_info(self.devices[0])
            if free_bytes >= 16 * 2**30:
                self.capture = "device"
        self._init_pinned_non_expert()
        self._init_fp8_shadow()
        self._init_sparse_expert_hooks()
        self._measured_act_per_tok: float | None = None
        if self._v3_fast and not self._stream_steps and self.n == 1 and self.ep is None:
            # All layers are GPU-resident; reclaim dead ~4 GiB slot buffers immediately.
            self.slots = [[]]
            torch.cuda.empty_cache()
        if self.options.compile_layers and self.is_cuda and not self.options.pin_non_expert:
            torch._dynamo.config.cache_size_limit = max(256, torch._dynamo.config.cache_size_limit)
            torch._dynamo.config.recompile_limit = max(256, getattr(torch._dynamo.config, "recompile_limit", 8))
            for dev_slots in self.slots:
                for slot in dev_slots:
                    slot.enable_compile()
            for layer_idx, mod in self.resident_modules.items():
                self.resident_compiled[layer_idx] = torch.compile(mod, dynamic=False)

    # ================================================================ public
    def step(self, chunks: list[Chunk]) -> dict[str, Any]:
        """One optimizer step. ``len(chunks)`` must be a multiple of the worker count."""
        if not chunks or len(chunks) % self.n:
            raise ValueError(f"need a positive multiple of {self.n} chunks, got {len(chunks)}")
        timer = Timer()
        started = time.perf_counter()
        self._reset_peaks()
        self._reset_step_transfer()
        synchronize(self.devices)
        self._check_packing(chunks)
        if self.ep is not None:
            self.ep.reset()
            assign = balance_equal_counts(chunks, self.n)
        else:
            assign = balance_chunks(chunks, self.n)

        with timer("forward"):
            self._reserve_arenas(assign)
            states = self._map(lambda d: self._forward(d, assign[d], keep=True),
                               [(d,) for d in range(self.n)])
            synchronize(self.devices)
            self._finalize_active_experts()

        with timer("head"):
            head_grads = [self._zeros_like_head(d) for d in range(self.n)]
            outs = self.pool.map(lambda d: [self._head(d, s, head_grads[d]) for s in states[d]],
                                 [(d,) for d in range(self.n)])
            supervised = sum(o[1] for dev in outs for o in dev)
            norm_grads = self._sum_norm_grads(outs)
            synchronize(self.devices)
            loss_sum = sum(float(o[0]) for dev in outs for o in dev)  # already synchronized
        if supervised == 0:
            raise ValueError("step has no supervised tokens")
        loss_scale = float(supervised)

        grad_norms: dict[int, float] = {}
        self._deferred_grads.clear()
        step_io_grads: dict[str, torch.Tensor] = {}
        if self.options.overlap:
            self._layers_overlapped(states, loss_scale, grad_norms, step_io_grads, timer)
        else:
            self._layers_serial(states, loss_scale, grad_norms, step_io_grads, timer)
        self._deferred_grads.clear()
        synchronize(self.devices)

        io_norm = None
        if self.options.train_io:
            for name, g in step_io_grads.items():
                norm_grads[name] = g if name not in norm_grads else norm_grads[name].add_(g)
            with timer("io_update"):
                io_norm = self._io_update(states, head_grads, norm_grads, loss_scale)
        for dev_states in states:
            dev_states.clear()
        synchronize(self.devices)
        self.step_index += 1
        total = time.perf_counter() - started
        input_tokens = sum(int(_unpack_chunk(chunk)[0].numel()) for chunk in chunks)
        record = {
            "step": self.step_index,
            "loss": loss_sum / supervised,
            "supervised_tokens": supervised,
            "input_tokens": input_tokens,
            "seconds": round(total, 3),
            "tok_per_s": round(supervised / total, 1),
            "lr": self.lr,
            "grad_norm_mean": sum(grad_norms.values()) / max(1, len(grad_norms)),
            "grad_norm_max": max(grad_norms.values(), default=0.0),
            "io_grad_norm": io_norm,
            "phases": timer.rounded(),
            "memory": self.memory_report(),
            "transfer": dict(self._step_transfer),
        }
        return record

    def snapshot_reference(self, *, pin: bool = False) -> ReferenceSnapshot:
        """Capture a frozen host-RAM snapshot of the current model weights for KL penalty.

        Lives entirely in host RAM (zero additional GPU VRAM). Pass the returned
        :class:`ReferenceSnapshot` to :meth:`compute_logprobs` or :meth:`step_grpo`.
        """
        self.sync_resident_to_host()
        ref_store = self.store.clone(pin=pin)
        ref_io = {k: v.detach().cpu().clone() for k, v in self.io_masters.items()}
        return ReferenceSnapshot(store=ref_store, io_masters=ref_io)

    @torch.no_grad()
    def compute_logprobs(
        self,
        chunks: list[Chunk],
        *,
        ref_snapshot: ReferenceSnapshot | None = None,
    ) -> list[torch.Tensor]:
        """Stream per-token log-probabilities for ``chunks`` without allocating ``[B, T, V]``.

        When ``ref_snapshot`` is given, streams from the frozen host-RAM snapshot
        through the existing GPU slots without doubling GPU VRAM or mutating live
        policy weights.

        Returns one CPU float32 tensor of shape ``[rows, width]`` per chunk (in
        caller order) where ``out[r, t] = log pi(labels[r, t] | input_ids[r, :t])``
        on supervised same-document positions and ``0.0`` elsewhere.
        """
        if not chunks:
            return []
        self._check_packing(chunks)
        assign_idx: list[list[tuple[int, Chunk]]] = [[] for _ in range(self.n)]
        for i, ch in enumerate(chunks):
            assign_idx[i % self.n].append((i, ch))
        assign = [[ch for _, ch in bucket] for bucket in assign_idx]

        swapped_io = ref_snapshot is not None and bool(ref_snapshot.io_masters)
        if swapped_io:
            assert ref_snapshot is not None
            for replica in self.replicas:
                self.adapter.refresh_replica(replica, ref_snapshot.io_masters)
        try:
            store_override = ref_snapshot.store if ref_snapshot is not None else None
            force_stream = ref_snapshot is not None
            if self.ep is not None:
                self.ep.reset()
                rounds = max(len(a) for a in assign)
                states = self._map(
                    lambda d: self._forward(
                        d, assign[d], keep=False, rounds=rounds,
                        store_override=store_override, force_stream=force_stream,
                    ),
                    [(d,) for d in range(self.n)],
                )
            else:
                states = self.pool.map(
                    lambda d: self._forward(
                        d, assign[d], keep=False,
                        store_override=store_override, force_stream=force_stream,
                    ) if assign[d] else [],
                    [(d,) for d in range(self.n)],
                )
            softcap = self.adapter.logit_softcap()
            results: list[torch.Tensor | None] = [None] * len(chunks)
            for d, dev_states in enumerate(states):
                replica = self.replicas[d]
                with device_ctx(self.devices[d]):
                    for (orig_i, _), state in zip(assign_idx[d], dev_states, strict=True):
                        assert state.tensors is not None
                        hidden = self.adapter.final_hidden_from_state(replica, state.tensors)
                        flat_all = hidden[:, :-1].reshape(-1, hidden.shape[-1])
                        valid, targets = _supervised_valid(state.labels, state.position_ids)
                        flat = flat_all.index_select(0, valid)
                        count = int(targets.numel())
                        lp_vals = torch.empty(count, dtype=torch.float32, device=hidden.device)
                        for start in range(0, count, self.options.head_chunk_tokens):
                            end = min(start + self.options.head_chunk_tokens, count)
                            logits = F.linear(flat[start:end], replica.head_weight).float()
                            if softcap is not None:
                                logits = torch.tanh(logits / softcap) * softcap
                            t = targets[start:end]
                            lp_vals[start:end] = F.log_softmax(logits, dim=-1)[
                                torch.arange(end - start, device=hidden.device), t
                            ]
                            del logits
                        out_flat = torch.zeros(
                            state.labels.shape[0] * (state.labels.shape[1] - 1),
                            dtype=torch.float32,
                            device=hidden.device,
                        )
                        if count > 0:
                            out_flat.index_copy_(0, valid, lp_vals)
                        out = torch.zeros(state.labels.shape, dtype=torch.float32, device=hidden.device)
                        out[:, 1:].copy_(out_flat.view(state.labels.shape[0], state.labels.shape[1] - 1))
                        results[orig_i] = out.cpu()
                        state.tensors = None
            return [r for r in results if r is not None]
        finally:
            if swapped_io and self.io_masters:
                for replica in self.replicas:
                    self.adapter.refresh_replica(replica, self.io_masters)
            synchronize(self.devices)

    def step_grpo(
        self,
        chunks: list[Chunk],
        advantages: list[torch.Tensor],
        *,
        old_logprobs: list[torch.Tensor | None] | None = None,
        ref_logprobs: list[torch.Tensor | None] | None = None,
        ref_snapshot: ReferenceSnapshot | None = None,
        mode: str = "grpo",
        clip_eps_low: float = 0.2,
        clip_eps_high: float = 0.2,
        kl_beta: float = 0.0,
    ) -> dict[str, Any]:
        """One streaming GRPO or CISPO policy-gradient step (no critic network required).

        * ``advantages``: one tensor per chunk, either shape ``[rows]`` (per-sequence
          advantage broadcast across that row's supervised tokens) or ``[rows, width]``
          (per-token advantage aligned with ``labels``, supporting packed rows).
        * ``old_logprobs``: optional per-chunk old-policy log-probs (``[rows, width]``
          aligned with ``labels`` or flat ``[N_sup]``). When omitted, ratios are 1.0
          (on-policy single-step update).
        * ``ref_logprobs`` / ``ref_snapshot``: optional reference log-probs (or a frozen
          host-RAM :class:`ReferenceSnapshot` streamed with zero extra GPU VRAM) for
          the Schulman ``k3`` unbiased KL penalty ``kl_beta * (exp(log_ref - log_pi)
          - (log_ref - log_pi) - 1)``.
        """
        if mode not in ("grpo", "cispo"):
            raise ValueError(f"unknown mode {mode!r}; expected 'grpo' or 'cispo'")
        if not chunks or len(chunks) % self.n:
            raise ValueError(f"need a positive multiple of {self.n} chunks, got {len(chunks)}")
        if len(advantages) != len(chunks):
            raise ValueError(f"advantages length {len(advantages)} != chunks length {len(chunks)}")
        if old_logprobs is not None and len(old_logprobs) != len(chunks):
            raise ValueError(f"old_logprobs length {len(old_logprobs)} != chunks length {len(chunks)}")
        if ref_logprobs is not None and len(ref_logprobs) != len(chunks):
            raise ValueError(f"ref_logprobs length {len(ref_logprobs)} != chunks length {len(chunks)}")

        timer = Timer()
        started = time.perf_counter()
        self._reset_peaks()
        self._reset_step_transfer()
        synchronize(self.devices)
        self._check_packing(chunks)

        if float(kl_beta) > 0.0 and ref_logprobs is None:
            if ref_snapshot is None:
                raise ValueError("kl_beta > 0 requires ref_logprobs or ref_snapshot")
            with timer("ref_logprobs"):
                ref_logprobs = self.compute_logprobs(chunks, ref_snapshot=ref_snapshot)

        if self.ep is not None:
            self.ep.reset()
            worker_idxs = _balance_indices(chunks, self.n, equal_counts=True)
        else:
            worker_idxs = _balance_indices(chunks, self.n, equal_counts=False)
        assign_c = [[chunks[i] for i in idxs] for idxs in worker_idxs]
        assign_meta = [
            [
                (
                    advantages[i],
                    old_logprobs[i] if old_logprobs is not None else None,
                    ref_logprobs[i] if ref_logprobs is not None else None,
                )
                for i in idxs
            ]
            for idxs in worker_idxs
        ]

        with timer("forward"):
            self._reserve_arenas(assign_c)
            states = self._map(lambda d: self._forward(d, assign_c[d], keep=True),
                               [(d,) for d in range(self.n)])
            synchronize(self.devices)
            self._finalize_active_experts()

        with timer("head"):
            head_grads = [self._zeros_like_head(d) for d in range(self.n)]
            outs = self.pool.map(
                lambda d: [
                    self._head_grpo(
                        d, s, adv, old_lp, ref_lp, head_grads[d],
                        mode=mode,
                        clip_eps_low=clip_eps_low,
                        clip_eps_high=clip_eps_high,
                        kl_beta=kl_beta,
                    )
                    for s, (adv, old_lp, ref_lp) in zip(states[d], assign_meta[d], strict=True)
                ],
                [(d,) for d in range(self.n)],
            )
            supervised = sum(o[1] for dev in outs for o in dev)
            norm_grads: dict[str, torch.Tensor] = {}
            for dev in outs:
                for _, _, grads, _ in dev:
                    for name, g in grads.items():
                        g = g.to(self.io_device)
                        norm_grads[name] = g if name not in norm_grads else norm_grads[name].add_(g)
            synchronize(self.devices)
            loss_sum = sum(float(o[0]) for dev in outs for o in dev)
            pg_loss_sum = sum(float(o[3]["pg_loss_sum"]) for dev in outs for o in dev)
            kl_sum = sum(float(o[3]["kl_sum"]) for dev in outs for o in dev)
            ent_sum = sum(float(o[3]["entropy_sum"]) for dev in outs for o in dev)
            clip_count = sum(float(o[3]["clip_count"]) for dev in outs for o in dev)
            ratio_sum = sum(float(o[3]["ratio_sum"]) for dev in outs for o in dev)
            ratio_max = max((float(o[3]["ratio_max"]) for dev in outs for o in dev if o[1] > 0), default=0.0)
        if supervised == 0:
            raise ValueError("step_grpo has no supervised tokens")
        loss_scale = float(supervised)

        grad_norms: dict[int, float] = {}
        self._deferred_grads.clear()
        step_io_grads: dict[str, torch.Tensor] = {}
        if self.options.overlap:
            self._layers_overlapped(states, loss_scale, grad_norms, step_io_grads, timer)
        else:
            self._layers_serial(states, loss_scale, grad_norms, step_io_grads, timer)
        self._deferred_grads.clear()
        synchronize(self.devices)

        io_norm = None
        if self.options.train_io:
            for name, g in step_io_grads.items():
                norm_grads[name] = g if name not in norm_grads else norm_grads[name].add_(g)
            with timer("io_update"):
                io_norm = self._io_update(states, head_grads, norm_grads, loss_scale)
        for dev_states in states:
            dev_states.clear()
        synchronize(self.devices)
        self.step_index += 1
        total = time.perf_counter() - started
        input_tokens = sum(int(_unpack_chunk(chunk)[0].numel()) for chunk in chunks)
        return {
            "step": self.step_index,
            "mode": mode,
            "loss": loss_sum / supervised,
            "pg_loss": pg_loss_sum / supervised,
            "kl": kl_sum / supervised,
            "entropy": ent_sum / supervised,
            "clip_frac": clip_count / supervised,
            "ratio_mean": ratio_sum / supervised,
            "ratio_max": ratio_max,
            "supervised_tokens": supervised,
            "input_tokens": input_tokens,
            "seconds": round(total, 3),
            "tok_per_s": round(supervised / total, 1),
            "lr": self.lr,
            "grad_norm_mean": sum(grad_norms.values()) / max(1, len(grad_norms)),
            "grad_norm_max": max(grad_norms.values(), default=0.0),
            "io_grad_norm": io_norm,
            "phases": timer.rounded(),
            "memory": self.memory_report(),
            "transfer": dict(self._step_transfer),
        }

    @torch.no_grad()
    def evaluate(self, chunks: list[Chunk]) -> dict[str, float]:
        """Mean cross-entropy and greedy token accuracy on the supervised tokens."""
        if not chunks:
            return {"loss": float("nan"), "tokens": 0, "token_accuracy": float("nan")}
        self._check_packing(chunks)
        assign = balance_chunks(list(chunks), self.n)
        if self.ep is not None:
            self.ep.reset()
            rounds = max(len(a) for a in assign)
            states = self._map(lambda d: self._forward(d, assign[d], keep=False, rounds=rounds),
                               [(d,) for d in range(self.n)])
        else:
            states = self.pool.map(lambda d: self._forward(d, assign[d], keep=False) if assign[d] else [],
                                   [(d,) for d in range(self.n)])
        total, count, right = 0.0, 0, 0
        softcap = self.adapter.logit_softcap()
        for d, dev_states in enumerate(states):
            replica = self.replicas[d]
            with device_ctx(self.devices[d]):
                for state in dev_states:
                    assert state.tensors is not None
                    hidden = self.adapter.final_hidden_from_state(replica, state.tensors)
                    flat, targets = _supervised(hidden, state.labels, state.position_ids)
                    for start in range(0, targets.numel(), self.options.head_chunk_tokens):
                        end = min(start + self.options.head_chunk_tokens, targets.numel())
                        logits = F.linear(flat[start:end], replica.head_weight).float()
                        if softcap is not None:
                            logits = torch.tanh(logits / softcap) * softcap
                        total += float(F.cross_entropy(logits, targets[start:end], reduction="sum"))
                        right += int((logits.argmax(-1) == targets[start:end]).sum())
                    count += int(targets.numel())
        return {"loss": total / max(1, count), "tokens": count,
                "token_accuracy": right / max(1, count)}

    @torch.no_grad()
    def score_topk(
        self,
        chunks: list[Chunk],
        *,
        topk: int = 16,
        temperature: float = 1.0,
        weights: list[torch.Tensor | None] | None = None,
        blind_masks: list[torch.Tensor | None] | None = None,
        blind_guard_k: int = 16,
    ) -> list[TopKTargets]:
        """No-grad streaming pass returning compressed Top-K + tail ('other') teacher targets on CPU."""
        if not chunks:
            return []
        self._check_packing(chunks)
        # Preserve caller chunk order on single-worker; for multi-worker run round-robin and re-order.
        indexed = list(enumerate(chunks))
        assign_idx: list[list[tuple[int, Chunk]]] = [[] for _ in range(self.n)]
        for i, ch in indexed:
            assign_idx[i % self.n].append((i, ch))
        assign = [[ch for _, ch in bucket] for bucket in assign_idx]
        if self.ep is not None:
            self.ep.reset()
            rounds = max(len(a) for a in assign)
            states = self._map(lambda d: self._forward(d, assign[d], keep=False, rounds=rounds),
                               [(d,) for d in range(self.n)])
        else:
            states = self.pool.map(lambda d: self._forward(d, assign[d], keep=False) if assign[d] else [],
                                   [(d,) for d in range(self.n)])
        softcap = self.adapter.logit_softcap()
        inv_t = 1.0 / max(1e-6, float(temperature))
        results: list[TopKTargets | None] = [None] * len(chunks)
        for d, dev_states in enumerate(states):
            replica = self.replicas[d]
            with device_ctx(self.devices[d]):
                for (orig_i, _), state in zip(assign_idx[d], dev_states, strict=True):
                    assert state.tensors is not None
                    hidden = self.adapter.final_hidden_from_state(replica, state.tensors)
                    flat, targets = _supervised(hidden, state.labels, state.position_ids)
                    n_sup = int(targets.numel())
                    idx_parts, prob_parts, tail_parts = [], [], []
                    for start in range(0, n_sup, self.options.head_chunk_tokens):
                        end = min(start + self.options.head_chunk_tokens, n_sup)
                        logits = F.linear(flat[start:end], replica.head_weight).float()
                        if softcap is not None:
                            logits = torch.tanh(logits / softcap) * softcap
                        if inv_t != 1.0:
                            logits = logits * inv_t
                        probs = F.softmax(logits, dim=-1)
                        k = min(int(topk), probs.shape[-1])
                        tk_p, tk_i = torch.topk(probs, k=k, dim=-1)
                        p_tail = (1.0 - tk_p.sum(dim=-1)).clamp_min(0.0)
                        idx_parts.append(tk_i.to(device="cpu", dtype=torch.int32))
                        prob_parts.append(tk_p.to(device="cpu", dtype=torch.bfloat16))
                        tail_parts.append(p_tail.to(device="cpu", dtype=torch.float32))
                        del logits, probs
                    w_i = weights[orig_i] if weights is not None else None
                    bm_i = blind_masks[orig_i] if blind_masks is not None else None
                    results[orig_i] = TopKTargets(
                        indices=torch.cat(idx_parts, dim=0) if idx_parts else torch.empty((0, topk), dtype=torch.int32),
                        probs=torch.cat(prob_parts, dim=0) if prob_parts else torch.empty((0, topk), dtype=torch.bfloat16),
                        tail_prob=torch.cat(tail_parts, dim=0) if tail_parts else torch.empty((0,), dtype=torch.float32),
                        weights=w_i,
                        blind_mask=bm_i,
                        blind_guard_k=blind_guard_k,
                    )
                    state.tensors = None
        return [r for r in results if r is not None]

    def step_distill(
        self,
        chunks: list[Chunk],
        targets: list[TopKTargets],
        *,
        replay_chunks: list[Chunk] | None = None,
        replay_targets: list[TopKTargets] | None = None,
        replay_weight: float = 0.2,
        host_anchor: list[dict[str, torch.Tensor]] | None = None,
        host_anchor_beta: float = 0.0,
    ) -> dict[str, Any]:
        """One optimizer step using exact Top-K + Tail Forward-KL (FuSE-DiffSDPO).

        Optionally mixes cached function-space replay chunks in the same streaming pass
        (weighted by ``replay_weight``) and applies an optional CPU-RAM base-weight anchor
        (``host_anchor_beta``) at zero GPU VRAM cost.
        """
        if not chunks or len(chunks) != len(targets):
            raise ValueError("chunks and targets must be non-empty and equal length")
        all_chunks = list(chunks)
        all_targets = list(targets)
        is_replay = [False] * len(chunks)
        if replay_chunks:
            if replay_targets is None or len(replay_chunks) != len(replay_targets):
                raise ValueError("replay_chunks and replay_targets must have equal length")
            all_chunks.extend(replay_chunks)
            all_targets.extend(replay_targets)
            is_replay.extend([True] * len(replay_chunks))
        if len(all_chunks) % self.n:
            raise ValueError(f"total chunks ({len(all_chunks)}) must be a multiple of workers ({self.n})")

        timer = Timer()
        started = time.perf_counter()
        self._reset_peaks()
        synchronize(self.devices)
        self._check_packing(all_chunks)

        # Assign (chunk, target, is_replay) across workers
        assign_c: list[list[Chunk]] = [[] for _ in range(self.n)]
        assign_t: list[list[tuple[TopKTargets, bool]]] = [[] for _ in range(self.n)]
        for idx, (ch, tgt, rep) in enumerate(zip(all_chunks, all_targets, is_replay, strict=True)):
            w = idx % self.n
            assign_c[w].append(ch)
            assign_t[w].append((tgt, rep))
        if self.ep is not None:
            self.ep.reset()

        with timer("forward"):
            self._reserve_arenas(assign_c)
            states = self._map(lambda d: self._forward(d, assign_c[d], keep=True),
                               [(d,) for d in range(self.n)])
            synchronize(self.devices)

        with timer("head"):
            head_grads = [self._zeros_like_head(d) for d in range(self.n)]
            outs = self.pool.map(
                lambda d: [
                    self._head_distill(
                        d, s, tgt, head_grads[d],
                        loss_mult=(replay_weight if rep else 1.0),
                    )
                    for s, (tgt, rep) in zip(states[d], assign_t[d], strict=True)
                ],
                [(d,) for d in range(self.n)],
            )
            norm_grads: dict[str, torch.Tensor] = {}
            main_loss_sum, main_w_sum = 0.0, 0.0
            rep_loss_sum, rep_w_sum = 0.0, 0.0
            ent_sum, leakage_masked = 0.0, 0
            total_w_sum = 0.0
            for d, dev_outs in enumerate(outs):
                for (_, rep), (ls, es, ws, lm, grads) in zip(assign_t[d], dev_outs, strict=True):
                    for name, g in grads.items():
                        g = g.to(self.io_device)
                        norm_grads[name] = g if name not in norm_grads else norm_grads[name].add_(g)
                    if rep:
                        rep_loss_sum += float(ls)
                        rep_w_sum += ws
                    else:
                        main_loss_sum += float(ls)
                        main_w_sum += ws
                    ent_sum += float(es)
                    total_w_sum += ws
                    leakage_masked += lm
            synchronize(self.devices)

        if total_w_sum <= 0.0:
            raise ValueError("step_distill has no active supervised tokens (all weights/masks zero)")
        loss_scale = float(total_w_sum)

        grad_norms: dict[int, float] = {}
        self._deferred_grads.clear()
        step_io_grads: dict[str, torch.Tensor] = {}
        if self.options.overlap:
            self._layers_overlapped(states, loss_scale, grad_norms, step_io_grads, timer)
        else:
            self._layers_serial(states, loss_scale, grad_norms, step_io_grads, timer)
        self._deferred_grads.clear()
        synchronize(self.devices)

        io_norm = None
        if self.options.train_io:
            for name, g in step_io_grads.items():
                norm_grads[name] = g if name not in norm_grads else norm_grads[name].add_(g)
            with timer("io_update"):
                io_norm = self._io_update(states, head_grads, norm_grads, loss_scale)

        if host_anchor is not None and host_anchor_beta > 0.0:
            with timer("host_anchor"):
                self.sync_resident_to_host()
                with torch.no_grad():
                    for cur_d, base_d in zip(self.store.layers, host_anchor, strict=False):
                        for k, bt in base_d.items():
                            ct = cur_d.get(k)
                            if ct is not None and ct.is_floating_point():
                                ct.add_(bt - ct, alpha=host_anchor_beta)
                self.sync_host_to_resident()

        for dev_states in states:
            dev_states.clear()
        synchronize(self.devices)
        self.step_index += 1
        total = time.perf_counter() - started
        input_tokens = sum(int(_unpack_chunk(ch)[0].numel()) for ch in all_chunks)
        return {
            "step": self.step_index,
            "kl_loss": main_loss_sum / max(1e-9, main_w_sum),
            "replay_kl_loss": (rep_loss_sum / max(1e-9, rep_w_sum)) if rep_w_sum > 0 else None,
            "student_entropy": ent_sum / max(1e-9, total_w_sum),
            "active_weight_sum": round(total_w_sum, 2),
            "leakage_masked_tokens": leakage_masked,
            "input_tokens": input_tokens,
            "seconds": round(total, 3),
            "lr": self.lr,
            "grad_norm_mean": sum(grad_norms.values()) / max(1, len(grad_norms)),
            "grad_norm_max": max(grad_norms.values(), default=0.0),
            "io_grad_norm": io_norm,
            "phases": timer.rounded(),
            "memory": self.memory_report(),
        }

    def set_lr(self, lr: float) -> None:
        self.lr = lr
        self.optimizer.lr = lr

    def set_loop_passes(self, num_passes: int) -> None:
        """Dynamically switch loop pass count on looped adapters (e.g. Inkling-2-Mini)."""
        setter = getattr(self.adapter, "set_loop_passes", None)
        if setter is None:
            return
        setter(int(num_passes))
        self.schedule = self.adapter.execution_schedule()
        self.visit_count = {}
        self.first_step = {}
        for step_idx, spec in enumerate(self.schedule):
            self.visit_count[spec.layer] = self.visit_count.get(spec.layer, 0) + 1
            self.first_step.setdefault(spec.layer, step_idx)
        self._deferred_grads.clear()

    def memory_report(self) -> dict[str, Any]:
        report: dict[str, Any] = {
            "host_peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
            "masters_gib": round(self.store.nbytes() / 2**30, 3),
        }
        if self.is_cuda:
            report["gpu_peak_reserved_gib"] = [
                round(torch.cuda.max_memory_reserved(d) / 2**30, 2) for d in unique_devices(self.devices)]
        return report

    def close(self) -> None:
        self.sync_resident_to_host()
        self.pool.shutdown()
        self.update_pool.shutdown()
        self.driver.shutdown(wait=True)
        for arena in self.arenas:
            arena.release()

    @torch.no_grad()
    def sync_resident_to_host(self) -> None:
        """Copy GPU-resident layers & pinned non-expert tensors back into ``self.store``."""
        if self.resident_modules:
            device = self.devices[0]
            with device_ctx(device):
                for layer_idx, mod in self.resident_modules.items():
                    master = self.store.layers[layer_idx]
                    for key, tensor in mod.state_dict(keep_vars=False).items():
                        if key in master and master[key].data_ptr() != tensor.data_ptr():
                            master[key].copy_(tensor)
        if self.pinned_non_expert_params[0] or self.pinned_non_expert_buffers[0]:
            device = self.devices[0]
            with device_ctx(device):
                for layer_idx, pmap in self.pinned_non_expert_params[0].items():
                    master = self.store.layers[layer_idx]
                    for key, param in pmap.items():
                        if key in master and master[key].data_ptr() != param.data.data_ptr():
                            master[key].copy_(param.data)
                for layer_idx, bmap in self.pinned_non_expert_buffers[0].items():
                    master = self.store.layers[layer_idx]
                    for key, buf in bmap.items():
                        if key in master and master[key].data_ptr() != buf.data_ptr():
                            master[key].copy_(buf)
        synchronize(self.devices)

    @torch.no_grad()
    def sync_host_to_resident(self) -> None:
        """Copy host ``self.store`` weights into GPU-resident layers, pinned non-experts, and FP8 shadow."""
        if self.resident_modules:
            device = self.devices[0]
            with device_ctx(device):
                for layer_idx, mod in self.resident_modules.items():
                    master = self.store.layers[layer_idx]
                    for name, p in mod.named_parameters():
                        if name in master and p.data.data_ptr() != master[name].data_ptr():
                            p.data.copy_(master[name])
                    for name, buf in mod.named_buffers():
                        if name in master and buf.data_ptr() != master[name].data_ptr():
                            buf.data.copy_(master[name])
        for d in range(self.n):
            if not self.pinned_non_expert_params[d] and not self.pinned_non_expert_buffers[d]:
                continue
            with device_ctx(self.devices[d]):
                for layer_idx, pmap in self.pinned_non_expert_params[d].items():
                    master = self.store.layers[layer_idx]
                    for key, param in pmap.items():
                        if key in master and param.data.data_ptr() != master[key].data_ptr():
                            param.data.copy_(master[key])
                for layer_idx, bmap in self.pinned_non_expert_buffers[d].items():
                    master = self.store.layers[layer_idx]
                    for key, buf in bmap.items():
                        if key in master and buf.data_ptr() != master[key].data_ptr():
                            buf.data.copy_(master[key])
        if self.options.weight_stream == "fp8":
            for layer_idx, layer_map in self.store.fp8_shadow.items():
                for name in list(layer_map):
                    self.store.refresh_fp8_shadow(layer_idx, name)
        synchronize(self.devices)

    def _init_resident_layers(self) -> None:
        mode = "auto" if self.options.auto_pin_layers else self.options.resident_layers
        if mode not in ("none", "loop", "auto"):
            raise ValueError(f"unknown resident_layers {mode!r}; expected 'none', 'loop', or 'auto'")
        # Any layer whose HostStore tensors already live on GPU MUST be resident (zero-copy alias!)
        pre_gpu = [
            i for i, layer_d in enumerate(self.store.layers)
            if any(t.is_cuda for t in layer_d.values())
        ]
        candidates: list[int] = list(pre_gpu)
        if mode != "none" and self.n == 1:
            n_layers = len(self.store)
            layer_bytes = [
                sum(t.numel() * t.element_size() for t in self.store.layers[i].values())
                for i in range(n_layers)
            ]
            lg_itemsize = self._loop_grad_dtype().itemsize
            loop_grad_bytes = [
                sum(t.numel() * lg_itemsize for t in self.store.layers[i].values())
                if self.visit_count.get(i, 1) > 1
                else 0
                for i in range(n_layers)
            ]
            if mode == "loop":
                candidates.extend(
                    i for i, c in self.visit_count.items() if c > 1 and i not in pre_gpu
                )
            elif mode == "auto" and (self.is_cuda or self.options.gpu_vram_budget_gib is not None):
                if self.options.gpu_vram_budget_gib is not None:
                    budget_bytes = int(self.options.gpu_vram_budget_gib * 2**30)
                    # Estimate already-allocated fixed VRAM (slots + IO + replica + safety headroom)
                    slot_bytes = 2 * max(layer_bytes, default=0)
                    io_bytes = sum(t.numel() * t.element_size() for t in self.io_masters.values())
                    rep_bytes = (
                        self.replicas[0].embedding.numel() * self.replicas[0].embedding.element_size()
                        + (
                            0
                            if self.replicas[0].head_weight.data_ptr()
                            == self.replicas[0].embedding.data_ptr()
                            else self.replicas[0].head_weight.numel()
                            * self.replicas[0].head_weight.element_size()
                        )
                    )
                    non_exp_reserve = (
                        sum(
                            sum(
                                t.numel() * t.element_size()
                                for k, t in self.store.layers[i].items()
                                if k not in self._expert_keys[self.kinds[i]]
                            )
                            for i in range(n_layers)
                        )
                        if self.options.pin_non_expert
                        else 0
                    )
                    if self.is_cuda:
                        free_bytes, total_bytes = torch.cuda.mem_get_info(self.devices[0])
                        used_bytes = max(0, total_bytes - free_bytes)
                        safety = max(int(12 * 2**30), int(0.18 * budget_bytes))
                        avail = max(0, budget_bytes - used_bytes - non_exp_reserve - safety)
                    else:
                        safety = min(int(1.5 * 2**30), int(0.1 * budget_bytes))
                        avail = max(
                            0, budget_bytes - slot_bytes - io_bytes - rep_bytes - non_exp_reserve - safety
                        )
                else:
                    assert self.is_cuda
                    free_bytes, total_bytes = torch.cuda.mem_get_info(self.devices[0])
                    non_exp_reserve = (
                        sum(
                            sum(
                                t.numel() * t.element_size()
                                for k, t in self.store.layers[i].items()
                                if k not in self._expert_keys[self.kinds[i]]
                            )
                            for i in range(n_layers)
                        )
                        if self.options.pin_non_expert
                        else 0
                    )
                    # Reserve headroom for activations, head chunk, loop grads, and CUDA allocator overhead.
                    safety = max(int(12 * 2**30), int(0.20 * total_bytes))
                    avail = max(0, free_bytes - non_exp_reserve - safety)
                chosen = select_pinned_layers(
                    layer_bytes,
                    self.visit_count,
                    available_bytes=avail,
                    loop_grad_bytes=loop_grad_bytes,
                    pre_pinned=set(pre_gpu),
                )
                candidates.extend(chosen)

        if candidates:
            device = self.devices[0]
            with device_ctx(device):
                for layer_idx in sorted(set(candidates)):
                    mod = self.adapter.new_layer(layer_idx)
                    master = self.store.layers[layer_idx]
                    statics = self.store.statics[layer_idx]
                    # Zero-copy bind directly onto meta template so we never allocate a duplicate GPU copy!
                    for name, p in list(mod.named_parameters()):
                        owner_name, _, leaf = name.rpartition(".")
                        owner = mod.get_submodule(owner_name) if owner_name else mod
                        if name in master:
                            if master[name].device == device:
                                t = master[name]
                            else:
                                t = torch.empty(master[name].shape, dtype=master[name].dtype, device=device)
                                t.copy_(master[name])
                            owner._parameters[leaf] = torch.nn.Parameter(t, requires_grad=True)
                        else:
                            owner._parameters[leaf] = torch.nn.Parameter(
                                torch.empty(p.shape, dtype=p.dtype, device=device), requires_grad=True
                            )
                    persistent = set(master)
                    for name, buf in list(mod.named_buffers()):
                        owner_name, _, leaf = name.rpartition(".")
                        owner = mod.get_submodule(owner_name) if owner_name else mod
                        src = master[name] if name in persistent else statics.get(name)
                        if src is not None:
                            if src.device == device:
                                owner._buffers[leaf] = src
                            else:
                                t = torch.empty(src.shape, dtype=src.dtype, device=device)
                                t.copy_(src)
                                owner._buffers[leaf] = t
                        elif buf.device.type == "meta":
                            owner._buffers[leaf] = torch.zeros(buf.shape, dtype=buf.dtype, device=device)
                    mod.eval()
                    self.resident_modules[layer_idx] = mod

        self._stream_steps = [
            step_idx for step_idx, spec in enumerate(self.schedule)
            if spec.layer not in self.resident_modules
        ]
        self._stream_pos = {step_idx: pos for pos, step_idx in enumerate(self._stream_steps)}
        self._step_slot = {step_idx: pos % 2 for pos, step_idx in enumerate(self._stream_steps)}

    def _init_pinned_non_expert(self) -> None:
        """Optimization 3: pin all non-expert tensors of non-resident MoE layers on each worker."""
        if not self.options.pin_non_expert:
            return
        for layer_idx in range(len(self.store)):
            if layer_idx in self.resident_modules:
                continue
            kind = self.kinds[layer_idx]
            exp_keys = self._expert_keys[kind]
            if not exp_keys:
                continue  # dense layer: nothing to split
            master = self.store.layers[layer_idx]
            template = self.slots[0][0].modules[kind]
            param_names = {n for n, _ in template.named_parameters()}
            buf_names = {n for n, _ in template.named_buffers() if n in master}
            for d, device in enumerate(self.devices):
                pmap: dict[str, torch.nn.Parameter] = {}
                bmap: dict[str, torch.Tensor] = {}
                with device_ctx(device), torch.no_grad():
                    for name in param_names:
                        if name in exp_keys or name not in master:
                            continue
                        src = master[name]
                        if self.n == 1 and src.device == device:
                            t = src
                        else:
                            t = torch.empty(src.shape, dtype=src.dtype, device=device)
                            t.copy_(src)
                        pmap[name] = torch.nn.Parameter(t, requires_grad=True)
                    for name in buf_names:
                        if name in exp_keys:
                            continue
                        src = master[name]
                        if self.n == 1 and src.device == device:
                            t = src
                        else:
                            t = torch.empty(src.shape, dtype=src.dtype, device=device)
                            t.copy_(src)
                        bmap[name] = t
                self.pinned_non_expert_params[d][layer_idx] = pmap
                self.pinned_non_expert_buffers[d][layer_idx] = bmap

    def _init_fp8_shadow(self) -> None:
        """Optimization 5: build host-RAM per-row FP8 shadow for streamed routed MoE experts."""
        if self.options.weight_stream != "fp8":
            return
        dev = self.devices[0] if self.is_cuda else None
        for layer_idx in range(len(self.store)):
            if layer_idx in self.resident_modules:
                continue
            exp_keys = self._expert_keys[self.kinds[layer_idx]]
            if not exp_keys:
                continue
            self.store.build_fp8_shadow(
                layer_idx, exp_keys, pin=self.store.layer_pinned(layer_idx), device=dev
            )

    def _init_sparse_expert_hooks(self) -> None:
        """Optimization 4: record routed expert IDs hit during forward for sparse backward."""
        if not self.options.sparse_expert_backward or self.ep is not None:
            return
        for d in range(self.n):
            for slot in self.slots[d]:
                for module in slot.modules.values():
                    for _, (sub, _) in find_expert_modules(module).items():
                        self._attach_expert_tracker(sub, d)
        for mod in self.resident_modules.values():
            for _, (sub, _) in find_expert_modules(mod).items():
                self._attach_expert_tracker(sub, 0)

    def _attach_expert_tracker(self, expert_mod: torch.nn.Module, worker: int) -> None:
        def pre_hook(_mod, args):
            step_idx = self._tracking_step[worker]
            if step_idx is None or len(args) < 2:
                return
            top_k_index = args[1]
            if isinstance(top_k_index, torch.Tensor) and top_k_index.numel() > 0:
                hits = torch.unique(top_k_index.detach().reshape(-1)).tolist()
                bucket = self._step_active_experts[worker].setdefault(step_idx, set())
                bucket.update(int(h) for h in hits)

        expert_mod.register_forward_pre_hook(pre_hook)

    def _reset_step_transfer(self) -> None:
        with self._transfer_lock:
            self._step_transfer = {"h2d_bytes": 0, "d2h_bytes": 0, "dma_calls": 0}
        for d in range(self.n):
            self._step_active_experts[d].clear()
            self._tracking_step[d] = None
        self._layer_active_experts.clear()

    def _record_transfer(self, *, h2d_bytes: int = 0, d2h_bytes: int = 0, dma_calls: int = 0) -> None:
        with self._transfer_lock:
            self._step_transfer["h2d_bytes"] += int(h2d_bytes)
            self._step_transfer["d2h_bytes"] += int(d2h_bytes)
            self._step_transfer["dma_calls"] += int(dma_calls)

    def _finalize_active_experts(self) -> None:
        if not self.options.sparse_expert_backward or self.ep is not None:
            return
        by_layer: dict[int, set[int]] = {}
        for d in range(self.n):
            for step_idx, hits in self._step_active_experts[d].items():
                layer = self.schedule[step_idx].layer
                by_layer.setdefault(layer, set()).update(hits)
        self._layer_active_experts = {
            layer: torch.tensor(sorted(hits), dtype=torch.long)
            for layer, hits in by_layer.items()
        }

    def _stream_keys_for_layer(self, layer_idx: int, *, force_all: bool = False) -> set[str] | None:
        if force_all or not self.options.pin_non_expert:
            return None
        exp_keys = self._expert_keys[self.kinds[layer_idx]]
        return exp_keys if exp_keys else None

    def _backward_load_active_experts(self, d: int, step_idx: int) -> torch.Tensor | None:
        if not self.options.sparse_expert_backward or self.ep is not None:
            return None
        layer = self.schedule[step_idx].layer
        exp_keys = self._expert_keys[self.kinds[layer]]
        if not exp_keys:
            return None
        needed = set(self._step_active_experts[d].get(step_idx, ()))
        # On the final backward visit of a layer, this worker may update experts
        # activated on another worker or an earlier loop pass.
        if step_idx == self.first_step[layer]:
            layer_hits = self._layer_active_experts.get(layer)
            if layer_hits is not None:
                needed.update(int(x) for x in layer_hits.tolist())
        # If every expert is active, stay on the single-DMA flat fast path (zero overhead!).
        first_exp = next(iter(exp_keys))
        n_experts = self.store.layers[layer][first_exp].shape[0]
        if len(needed) >= n_experts:
            return None
        return torch.tensor(sorted(needed), dtype=torch.long)

    # =============================================================== forward
    def _check_packing(self, chunks: list[Chunk]) -> None:
        if not self.adapter.supports_packing and any(_unpack_chunk(chunk)[2] is not None for chunk in chunks):
            raise ValueError(f"{type(self.adapter).__name__} does not support packed chunks; "
                             "set data.pack: false")

    def _reserve_arenas(self, assign: list[list[Chunk]]) -> None:
        if self.capture != "host":
            return
        for d, chunks in enumerate(assign):
            numel = sum(self.adapter.anchor_numel(_unpack_chunk(chunk)[0]) for chunk in chunks)
            self.arenas[d].reserve(numel, self.options.compute_dtype)

    def _keep(self, d: int, tensor: torch.Tensor) -> torch.Tensor:
        if self.capture == "device" or tensor.numel() == 0:
            return tensor if self.capture == "device" else tensor.detach().cpu()
        host = self.arenas[d].take(tensor.shape, tensor.dtype)
        host.copy_(tensor, non_blocking=self.is_cuda and self.arenas[d].pinned)
        return host

    def _keep_state(self, d: int, tensors: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        return tuple(self._keep(d, t) for t in tensors)

    def _map(self, fn, items):
        """``pool.map``; under expert parallelism a failing worker breaks the
        exchange barrier so its peers raise instead of waiting forever."""
        if self.ep is None:
            return self.pool.map(fn, items)
        ep = self.ep

        def guarded(*args):
            try:
                return fn(*args)
            except BaseException:
                ep.abort()
                raise
        if self.pool.pool is None:
            return self.pool.map(guarded, items)
        futures = [self.pool.pool.submit(guarded, *item) for item in items]
        errors = [f.exception() for f in futures]
        # Report the worker that failed first, not the peers it released.
        root = next((e for e in errors if e is not None and not isinstance(e, threading.BrokenBarrierError)),
                    next((e for e in errors if e is not None), None))
        if root is not None:
            raise root
        return [f.result() for f in futures]

    def _embed_chunk(
        self,
        d: int,
        ids: torch.Tensor,
        multimodal: MultimodalInput | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute layer-0 hidden states and optional boolean ``visual_mask`` ``[B, S]``."""
        device = self.devices[d]
        replica = self.replicas[d]
        dtype = self.options.compute_dtype
        if multimodal is None:
            return self.adapter.embed(replica, ids).to(dtype), None

        if multimodal.inputs_embeds is not None:
            ext = multimodal.inputs_embeds.to(device=device, dtype=dtype)
            if multimodal.image_mask is not None:
                vm = multimodal.image_mask.to(device=device, dtype=torch.bool)
                text_h = self.adapter.embed(replica, ids).to(dtype)
                return torch.where(vm.unsqueeze(-1), ext, text_h), vm
            return ext, torch.ones_like(ids, dtype=torch.bool)

        if multimodal.image_embeds is not None:
            img_e = multimodal.image_embeds.to(device=device, dtype=dtype)
        elif multimodal.pixel_values is not None:
            img_e = self.adapter.encode_images(
                multimodal.pixel_values,
                multimodal.image_grid_thw,
                device=device,
                dtype=dtype,
                **multimodal.vision_kwargs,
            )
        else:
            return self.adapter.embed(replica, ids).to(dtype), None

        if multimodal.image_mask is not None:
            vm = multimodal.image_mask.to(device=device, dtype=torch.bool)
        else:
            tok_id = (
                multimodal.image_token_id
                if multimodal.image_token_id is not None
                else self.adapter.image_token_id()
            )
            if tok_id is None:
                raise ValueError("MultimodalInput requires image_mask or image_token_id")
            vm = ids.eq(int(tok_id))

        text_h = self.adapter.embed(replica, ids).to(dtype)
        if img_e.ndim == 3 and img_e.shape == text_h.shape:
            return torch.where(vm.unsqueeze(-1), img_e, text_h), vm
        n_placeholders = int(vm.sum())
        if img_e.shape[0] != n_placeholders:
            raise ValueError(
                f"image_embeds count ({img_e.shape[0]}) != placeholder tokens ({n_placeholders})"
            )
        if n_placeholders == 0:
            return text_h, vm
        hidden = text_h.masked_scatter(vm.unsqueeze(-1).expand_as(text_h), img_e)
        return hidden, vm

    def _compute_retain_from(self, d: int, states: list[ChunkState]) -> int:
        """Compute lowest schedule step_idx whose forward autograd graph should be retained.

        Retaining the tail of the schedule eliminates forward recomputation during replay
        while releasing activations first (highest step_idx -> lowest) before looped-layer
        deferred gradients peak. Returns ``len(self.schedule)`` when retention is disabled.
        """
        n_steps = len(self.schedule)
        if not (self._v3_fast and self.n == 1 and len(self.resident_modules) == len(self.store)):
            return n_steps
        env_override = os.environ.get("FUSE_RETAIN_STEPS", "").strip()
        if env_override:
            try:
                k = max(0, min(n_steps, int(env_override)))
                return n_steps - k
            except ValueError:
                pass
        device = self.devices[d]
        os_free, _ = torch.cuda.mem_get_info(device)
        cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        avail_bytes = os_free + cached_free

        total_tokens = sum(int(st.input_ids.numel()) for st in states)

        shared_layers = [layer for layer, c in self.visit_count.items() if c > 1]
        if shared_layers:
            lg_itemsize = self._loop_grad_dtype().itemsize
            shared_grad_bytes = sum(
                t.numel() * lg_itemsize
                for i in shared_layers
                for t in self.store.layers[i].values()
            )
            # Peak deferred-grad memory occurs at the lowest step_idx of the highest loop pass.
            last_pass_steps = [
                step_idx for step_idx, spec in enumerate(self.schedule)
                if self.visit_count[spec.layer] > 1 and step_idx > self.first_step[spec.layer]
            ]
            # Steps above the peak are already freed before deferred grads finish accumulating.
            peak_step = max(last_pass_steps) - len(shared_layers) + 1 if last_pass_steps else n_steps
            n_freed_before_peak = max(0, n_steps - peak_step)
        else:
            shared_grad_bytes = 0
            n_freed_before_peak = n_steps

        if self._measured_act_per_tok is None:
            # Step 1-2 calibration: retain only tail steps that are 100% freed BEFORE
            # looped-layer deferred grads peak (guaranteed zero-OOM); measure exact bytes/tok on Step 2.
            est_per_step = max(1, total_tokens * 220_000)
            k_cal = min(n_freed_before_peak, max(0, (avail_bytes - 16 * 2**30) // est_per_step))
            return n_steps - k_cal

        act_per_step = max(1, int(self._measured_act_per_tok * total_tokens * 1.05))
        head_reserve = 11 * 2**30
        bwd_reserve = 11 * 2**30
        k1 = max(0, (avail_bytes - head_reserve) // act_per_step)
        k2_extra = max(0, (avail_bytes - bwd_reserve - shared_grad_bytes) // act_per_step)
        k2 = n_freed_before_peak + k2_extra
        k = min(n_steps, k1, k2)
        return n_steps - k

    def _forward(
        self,
        d: int,
        chunks: list[Chunk],
        keep: bool,
        rounds: int | None = None,
        *,
        store_override: HostStore | None = None,
        force_stream: bool = False,
    ) -> list[ChunkState]:
        device = self.devices[d]
        replica = self.replicas[d]
        active_store = store_override or self.store
        use_resident = not force_stream and store_override is None
        states: list[ChunkState] = []
        with device_ctx(device), torch.no_grad():
            for chunk in chunks:
                input_ids, labels, position_ids, multimodal = _unpack_chunk(chunk)
                ids = input_ids.to(device)
                hidden, visual_mask = self._embed_chunk(d, ids, multimodal)
                pos_d = position_ids.to(device) if position_ids is not None else None
                if pos_d is not None:
                    context = self.adapter.chunk_context(replica, ids, hidden, position_ids=pos_d)
                else:
                    context = self.adapter.chunk_context(replica, ids, hidden)
                init_tensors = self.adapter.initial_state(replica, hidden)
                states.append(
                    ChunkState(
                        ids,
                        labels.to(device),
                        context,
                        init_tensors,
                        position_ids=pos_d,
                        visual_mask=visual_mask,
                    )
                )
            if use_resident:
                stream_steps = self._stream_steps
                stream_pos = self._stream_pos
                step_slot = self._step_slot
            else:
                stream_steps = list(range(len(self.schedule)))
                stream_pos = {idx: idx for idx in stream_steps}
                step_slot = {idx: idx % 2 for idx in stream_steps}
            ws = "bf16" if not use_resident else self.options.weight_stream
            if stream_steps and not self.slots[d]:
                self.slots[d] = [
                    build_slot(
                        self.adapter,
                        active_store,
                        self.representatives,
                        device,
                        expert_worker=d if self.ep is not None else None,
                        n_workers=self.n,
                        kinds=self.kinds,
                        pin_non_expert=self.options.pin_non_expert,
                        weight_stream=ws,
                    )
                    for _ in range(2)
                ]
            if stream_steps:
                first_stream_layer = self.schedule[stream_steps[0]].layer
                first_kind = self.kinds[first_stream_layer]
                b, c = load_layer(
                    self.slots[d][0],
                    first_kind,
                    first_stream_layer,
                    active_store,
                    self.copy_streams[d],
                    device,
                    only_keys=self._stream_keys_for_layer(first_stream_layer, force_all=not use_resident),
                    expert_keys=self._expert_keys[first_kind],
                    weight_stream=ws,
                    allow_flat=use_resident,
                )
                if keep:
                    self._record_transfer(h2d_bytes=b, dma_calls=c)
            retain_from = self._compute_retain_from(d, states) if (keep and use_resident) else len(self.schedule)
            self._last_retain_steps = 0
            _retain_alloc_start: int | None = None
            try:
                for step_idx, spec in enumerate(self.schedule):
                    layer = spec.layer
                    kind = self.kinds[layer]
                    is_res_layer = use_resident and layer in self.resident_modules
                    if is_res_layer:
                        module = self.resident_compiled.get(layer, self.resident_modules[layer])
                    else:
                        s = step_slot[step_idx]
                        slot = self.slots[d][s]
                        wait_loaded(slot, device)
                        if use_resident and layer in self.pinned_non_expert_params[d]:
                            slot.bind_pinned(
                                kind,
                                self.pinned_non_expert_params[d][layer],
                                self.pinned_non_expert_buffers[d].get(layer),
                            )
                        else:
                            slot.bind_pinned(kind, None, None)
                        spos = stream_pos[step_idx]
                        if spos + 1 < len(stream_steps):
                            next_layer = self.schedule[stream_steps[spos + 1]].layer
                            next_kind = self.kinds[next_layer]
                            b, c = load_layer(
                                self.slots[d][1 - s],
                                next_kind,
                                next_layer,
                                active_store,
                                self.copy_streams[d],
                                device,
                                only_keys=self._stream_keys_for_layer(
                                    next_layer, force_all=not use_resident
                                ),
                                expert_keys=self._expert_keys[next_kind],
                                weight_stream=ws,
                                allow_flat=use_resident,
                            )
                            if keep:
                                self._record_transfer(h2d_bytes=b, dma_calls=c)
                        module = slot.call_module(kind)
                    if keep and self.options.sparse_expert_backward and self.ep is None:
                        self._tracking_step[d] = step_idx
                    retain_this = keep and is_res_layer and step_idx >= retain_from
                    if retain_this and self.is_cuda:
                        os_free, _ = torch.cuda.mem_get_info(device)
                        cached_free = max(
                            0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
                        )
                        if (os_free + cached_free) < 12 * 2**30:
                            retain_this = False
                            retain_from = len(self.schedule)
                    if retain_this:
                        if _retain_alloc_start is None and self.is_cuda:
                            _retain_alloc_start = torch.cuda.memory_allocated(device)
                        self._last_retain_steps += 1
                    for state in states:
                        assert state.tensors is not None
                        if retain_this:
                            leaves = tuple(t.detach().requires_grad_(True) for t in state.tensors)
                            with torch.enable_grad():
                                out_tensors, next_carry = self.adapter.step_forward(
                                    spec, module, leaves, state.context, state.carry, replica
                                )
                            state.anchors.append(None)
                            state.retained.append((leaves, out_tensors))
                            state.carries.append(None)
                            state.tensors = tuple(o.detach() for o in out_tensors)
                            state.carry = next_carry
                        else:
                            if keep:
                                state.anchors.append(self._keep_state(d, state.tensors))
                                state.retained.append(None)
                                state.carries.append(state.carry)
                            state.tensors, state.carry = self.adapter.step_forward(
                                spec, module, state.tensors, state.context, state.carry, replica)
                    if self.ep is not None and rounds and self.sharded[kind]:
                        raw_mod = (
                            self.resident_modules[layer]
                            if (use_resident and layer in self.resident_modules)
                            else self.slots[d][step_slot[step_idx]].modules[kind]
                        )
                        for _ in range(rounds - len(states)):
                            self.ep.idle_round(d, raw_mod)
            finally:
                self._tracking_step[d] = None
            if (
                _retain_alloc_start is not None
                and self._last_retain_steps > 0
                and self._measured_act_per_tok is None
                and self.step_index >= 1
                and self.is_cuda
            ):
                delta_bytes = max(0, torch.cuda.memory_allocated(device) - _retain_alloc_start)
                total_tok = max(1, sum(int(st.input_ids.numel()) for st in states))
                if delta_bytes > 0:
                    self._measured_act_per_tok = delta_bytes / (self._last_retain_steps * total_tok)
        return states

    # ================================================================== head
    def _zeros_like_head(self, d: int) -> torch.Tensor | None:
        if not self.options.train_io:
            return None
        weight = self.replicas[d].head_weight
        return torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)

    def _head(self, d: int, state: ChunkState, head_grad: torch.Tensor | None):
        replica = self.replicas[d]
        device = self.devices[d]
        softcap = self.adapter.logit_softcap()
        with device_ctx(device):
            assert state.tensors is not None
            leaves = tuple(t.detach().requires_grad_(True) for t in state.tensors)
            norm_items = list(replica.trainable.items()) if self.options.train_io else []
            norm_params = tuple(p for _, p in norm_items)
            with torch.enable_grad():
                final = self.adapter.final_hidden_from_state(replica, leaves)
            flat_all = final.detach()[:, :-1].reshape(-1, final.shape[-1])
            valid, targets = _supervised_valid(state.labels, state.position_ids)
            flat = flat_all.index_select(0, valid)
            count = int(targets.numel())
            weight = replica.head_weight
            hidden_grad = torch.empty_like(flat)
            loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            step = self.options.head_chunk_tokens
            used_triton_head = False
            if (
                self._v3_fast
                and count > 0
                and weight.dtype in (torch.bfloat16, torch.float16)
                and flat.dtype == weight.dtype
            ):
                try:
                    from halo.kernels.inkling2_head import _softcap_ce_fwd_bwd_inplace_kernel
                except Exception:  # noqa: BLE001
                    _softcap_ce_fwd_bwd_inplace_kernel = None
                if _softcap_ce_fwd_bwd_inplace_kernel is not None:
                    chunk_sz = min(step, 2048, count)
                    vocab_size = weight.shape[0]
                    w_t = weight.t()
                    logits_buf = torch.empty((chunk_sz, vocab_size), dtype=weight.dtype, device=device)
                    chunk_losses = torch.empty((chunk_sz,), dtype=torch.float32, device=device)
                    dummy_pred = torch.empty((1,), dtype=torch.int64, device=device)
                    inv_scale_t = torch.ones((), dtype=torch.float32, device=device)
                    dw_buf = (
                        torch.empty(weight.shape, dtype=weight.dtype, device=device)
                        if head_grad is not None
                        else None
                    )
                    has_cap = softcap is not None
                    cap_val = float(softcap) if has_cap else 1.0
                    for start in range(0, count, chunk_sz):
                        end = min(start + chunk_sz, count)
                        m = end - start
                        x = flat[start:end]
                        t = targets[start:end].contiguous()
                        logits = logits_buf[:m]
                        torch.mm(x, w_t, out=logits)
                        _softcap_ce_fwd_bwd_inplace_kernel[(m,)](
                            logits,
                            t,
                            chunk_losses,
                            dummy_pred,
                            logits.stride(0),
                            vocab_size,
                            inv_scale_t,
                            SOFTCAP=cap_val,
                            HAS_SOFTCAP=has_cap,
                            IGNORE_INDEX=-100,
                            COMPUTE_PRED=False,
                            BLOCK_V=2048,
                            num_warps=8,
                        )
                        loss_sum += chunk_losses[:m].sum()
                        hidden_grad[start:end] = torch.mm(logits, weight)
                        if head_grad is not None and dw_buf is not None:
                            torch.mm(logits.t(), x, out=dw_buf)
                            head_grad.add_(dw_buf)
                    del logits_buf, chunk_losses, dummy_pred, inv_scale_t, dw_buf
                    used_triton_head = True
            if not used_triton_head:
                for start in range(0, count, step):
                    end = min(start + step, count)
                    x = flat[start:end]
                    logits = F.linear(x, weight).float()
                    if softcap is not None:
                        tanh_u = torch.tanh(logits / softcap)
                        logits = tanh_u * softcap
                    t = targets[start:end]
                    loss_sum += F.cross_entropy(logits, t, reduction="sum")
                    probs = logits.softmax(dim=-1)
                    probs[torch.arange(end - start, device=device), t] -= 1.0
                    if softcap is not None:
                        probs.mul_(1.0 - tanh_u * tanh_u)
                        del tanh_u
                    hidden_grad[start:end] = torch.mm(probs.to(weight.dtype), weight).to(hidden_grad.dtype)
                    if head_grad is not None:
                        head_grad.addmm_(probs.transpose(0, 1), x.float())
                    del logits, probs
            grad_flat = torch.zeros_like(flat_all)
            if count > 0:
                grad_flat.index_copy_(0, valid, hidden_grad)
            grad_final = torch.zeros_like(final)
            grad_final[:, :-1].copy_(grad_flat.view(final.shape[0], final.shape[1] - 1, final.shape[2]))
            grads = torch.autograd.grad(
                final, (*leaves, *norm_params), grad_outputs=grad_final, allow_unused=True
            )
            n_leaves = len(leaves)
            state.upstream = tuple(g.detach() if g is not None else None for g in grads[:n_leaves])
            state.tensors = None
            io_grads = {
                name: g.float()
                for (name, _), g in zip(norm_items, grads[n_leaves:], strict=True)
                if g is not None
            }
            return loss_sum, count, io_grads

    def _head_grpo(
        self,
        d: int,
        state: ChunkState,
        advantages: torch.Tensor,
        old_logprobs: torch.Tensor | None,
        ref_logprobs: torch.Tensor | None,
        head_grad: torch.Tensor | None,
        *,
        mode: str = "grpo",
        clip_eps_low: float = 0.2,
        clip_eps_high: float = 0.2,
        kl_beta: float = 0.0,
    ):
        replica = self.replicas[d]
        device = self.devices[d]
        softcap = self.adapter.logit_softcap()
        with device_ctx(device):
            assert state.tensors is not None
            leaves = tuple(t.detach().requires_grad_(True) for t in state.tensors)
            norm_items = list(replica.trainable.items()) if self.options.train_io else []
            norm_params = tuple(p for _, p in norm_items)
            with torch.enable_grad():
                final = self.adapter.final_hidden_from_state(replica, leaves)
            flat_all = final.detach()[:, :-1].reshape(-1, final.shape[-1])
            valid, targets = _supervised_valid(state.labels, state.position_ids)
            flat = flat_all.index_select(0, valid)
            count = int(targets.numel())
            rows, width = state.labels.shape

            adv_flat = _select_per_token(advantages, valid, rows, width, device=device, allow_row_broadcast=True)
            old_flat = (
                _select_per_token(old_logprobs, valid, rows, width, device=device, allow_row_broadcast=False)
                if old_logprobs is not None
                else None
            )
            ref_flat = (
                _select_per_token(ref_logprobs, valid, rows, width, device=device, allow_row_broadcast=False)
                if ref_logprobs is not None
                else None
            )

            weight = replica.head_weight
            hidden_grad = torch.empty_like(flat)
            loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            zero = torch.zeros((), dtype=torch.float32, device=device)
            agg = {
                "pg_loss_sum": zero.clone(),
                "kl_sum": zero.clone(),
                "entropy_sum": zero.clone(),
                "clip_count": zero.clone(),
                "ratio_sum": zero.clone(),
                "ratio_max": zero.clone(),
            }
            step = self.options.head_chunk_tokens
            for start in range(0, count, step):
                end = min(start + step, count)
                x = flat[start:end]
                logits = F.linear(x, weight).float()
                if softcap is not None:
                    tanh_u = torch.tanh(logits / softcap)
                    logits = tanh_u * softcap
                ls, grad_logits, stats = grpo_loss_and_grad(
                    logits,
                    targets[start:end],
                    adv_flat[start:end],
                    old_logprobs=old_flat[start:end] if old_flat is not None else None,
                    ref_logprobs=ref_flat[start:end] if ref_flat is not None else None,
                    mode=mode,
                    clip_eps_low=clip_eps_low,
                    clip_eps_high=clip_eps_high,
                    kl_beta=kl_beta,
                )
                loss_sum += ls
                agg["pg_loss_sum"] += stats["pg_loss_sum"]
                agg["kl_sum"] += stats["kl_sum"]
                agg["entropy_sum"] += stats["entropy_sum"]
                agg["clip_count"] += stats["clip_count"]
                agg["ratio_sum"] += stats["ratio_sum"]
                agg["ratio_max"] = torch.maximum(agg["ratio_max"], stats["ratio_max"])
                if softcap is not None:
                    grad_logits.mul_(1.0 - tanh_u * tanh_u)
                    del tanh_u
                hidden_grad[start:end] = torch.mm(grad_logits.to(weight.dtype), weight).to(hidden_grad.dtype)
                if head_grad is not None:
                    head_grad.addmm_(grad_logits.transpose(0, 1), x.float())
                del logits, grad_logits

            grad_flat = torch.zeros_like(flat_all)
            if count > 0:
                grad_flat.index_copy_(0, valid, hidden_grad)
            grad_final = torch.zeros_like(final)
            grad_final[:, :-1].copy_(grad_flat.view(final.shape[0], final.shape[1] - 1, final.shape[2]))
            grads = torch.autograd.grad(
                final, (*leaves, *norm_params), grad_outputs=grad_final, allow_unused=True
            )
            n_leaves = len(leaves)
            state.upstream = tuple(g.detach() if g is not None else None for g in grads[:n_leaves])
            state.tensors = None
            io_grads = {
                name: g.float()
                for (name, _), g in zip(norm_items, grads[n_leaves:], strict=True)
                if g is not None
            }
            return loss_sum, count, io_grads, agg

    def _head_distill(
        self,
        d: int,
        state: ChunkState,
        tgt: TopKTargets,
        head_grad: torch.Tensor | None,
        *,
        loss_mult: float = 1.0,
    ):
        replica = self.replicas[d]
        device = self.devices[d]
        softcap = self.adapter.logit_softcap()
        with device_ctx(device):
            assert state.tensors is not None
            leaves = tuple(t.detach().requires_grad_(True) for t in state.tensors)
            norm_items = list(replica.trainable.items()) if self.options.train_io else []
            norm_params = tuple(p for _, p in norm_items)
            with torch.enable_grad():
                final = self.adapter.final_hidden_from_state(replica, leaves)
            flat_all = final.detach()[:, :-1].reshape(-1, final.shape[-1])
            valid, _ = _supervised_valid(state.labels, state.position_ids)
            flat = flat_all.index_select(0, valid)
            count = int(valid.numel())
            if count != int(tgt.indices.shape[0]):
                raise ValueError(f"TopKTargets length {tgt.indices.shape[0]} != supervised tokens {count}")

            weight = replica.head_weight
            hidden_grad = torch.empty_like(flat)
            loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            ent_sum = torch.zeros((), dtype=torch.float32, device=device)
            eff_w_total = 0.0
            leakage_masked = 0
            step = self.options.head_chunk_tokens
            for start in range(0, count, step):
                end = min(start + step, count)
                x = flat[start:end]
                logits = F.linear(x, weight).float()
                if softcap is not None:
                    tanh_u = torch.tanh(logits / softcap)
                    logits = tanh_u * softcap
                w_slice = tgt.weights[start:end] if tgt.weights is not None else None
                bm_slice = tgt.blind_mask[start:end] if tgt.blind_mask is not None else None
                ls, grad_logits, es, ews, lm = topk_tail_kl_loss_and_grad(
                    logits,
                    tgt.indices[start:end].to(device=device),
                    tgt.probs[start:end].to(device=device),
                    tgt.tail_prob[start:end].to(device=device),
                    weights=w_slice,
                    blind_mask=bm_slice,
                    blind_guard_k=tgt.blind_guard_k,
                )
                loss_sum += ls * loss_mult
                ent_sum += es * loss_mult
                eff_w_total += ews * loss_mult
                leakage_masked += lm
                if loss_mult != 1.0:
                    grad_logits.mul_(loss_mult)
                if softcap is not None:
                    grad_logits.mul_(1.0 - tanh_u * tanh_u)
                    del tanh_u
                hidden_grad[start:end] = torch.mm(grad_logits.to(weight.dtype), weight).to(hidden_grad.dtype)
                if head_grad is not None:
                    head_grad.addmm_(grad_logits.transpose(0, 1), x.float())
                del logits, grad_logits
            grad_flat = torch.zeros_like(flat_all)
            grad_flat.index_copy_(0, valid, hidden_grad)
            grad_final = torch.zeros_like(final)
            grad_final[:, :-1].copy_(grad_flat.view(final.shape[0], final.shape[1] - 1, final.shape[2]))
            grads = torch.autograd.grad(
                final, (*leaves, *norm_params), grad_outputs=grad_final, allow_unused=True
            )
            n_leaves = len(leaves)
            state.upstream = tuple(g.detach() if g is not None else None for g in grads[:n_leaves])
            state.tensors = None
            io_grads = {
                name: g.float()
                for (name, _), g in zip(norm_items, grads[n_leaves:], strict=True)
                if g is not None
            }
            return loss_sum, ent_sum, eff_w_total, leakage_masked, io_grads

    def _sum_norm_grads(self, outs) -> dict[str, torch.Tensor]:
        total: dict[str, torch.Tensor] = {}
        for dev in outs:
            for _, _, grads in dev:
                for name, g in grads.items():
                    g = g.to(self.io_device)
                    total[name] = g if name not in total else total[name].add_(g)
        return total

    # ================================================================ replay
    def _replay(
        self, d: int, s: int | None, step_idx: int, states: list[ChunkState]
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        spec = self.schedule[step_idx]
        layer = spec.layer
        device = self.devices[d]
        replica = self.replicas[d]
        is_resident = layer in self.resident_modules
        kind = self.kinds[layer]
        if is_resident:
            raw_module = self.resident_modules[layer]
            module = self.resident_compiled.get(layer, raw_module)
            slot = None
        else:
            assert s is not None
            slot = self.slots[d][s]
            if layer in self.pinned_non_expert_params[d]:
                slot.bind_pinned(
                    kind,
                    self.pinned_non_expert_params[d][layer],
                    self.pinned_non_expert_buffers[d].get(layer),
                )
            else:
                slot.bind_pinned(kind, None, None)
            raw_module = slot.modules[kind]
            module = slot.call_module(kind)
        is_shared = self.visit_count[layer] > 1
        names_params = [
            (name, p) for name, p in raw_module.named_parameters()
            if not (self.options.freeze_loop_experts and is_shared and "experts" in name)
        ]
        names = [name for name, _ in names_params]
        params = tuple(p for _, p in names_params)
        acc: list[torch.Tensor | None] = [None] * len(params)
        rep_items = self.adapter.step_replica_params(spec, replica) if self.options.train_io else []
        rep_params = tuple(p for _, p in rep_items)
        rep_acc: list[torch.Tensor | None] = [None] * len(rep_params)
        limit = self.options.fp32_accum_max_numel
        with device_ctx(device):
            if slot is not None:
                wait_loaded(slot, device)
            for state in states:
                assert state.upstream is not None
                retained_pair = state.retained[step_idx] if step_idx < len(state.retained) else None
                if retained_pair is not None:
                    leaves, out_tensors = retained_pair
                    state.retained[step_idx] = None
                else:
                    anchor_tuple = state.anchors[step_idx]
                    assert anchor_tuple is not None
                    leaves = tuple(
                        a.to(device, non_blocking=True).detach().requires_grad_(True)
                        for a in anchor_tuple
                    )
                    with torch.enable_grad():
                        out_tensors, _ = self.adapter.step_forward(
                            spec, module, leaves, state.context, state.carries[step_idx], replica
                        )
                active_outs: list[torch.Tensor] = []
                active_ups: list[torch.Tensor] = []
                for o, u in zip(out_tensors, state.upstream, strict=True):
                    if u is not None and o.requires_grad and o.numel() > 0:
                        active_outs.append(o)
                        active_ups.append(u.to(o.dtype))
                n_leaves = len(leaves)
                n_params = len(params)
                if active_outs:
                    grads = torch.autograd.grad(
                        active_outs,
                        (*leaves, *params, *rep_params),
                        grad_outputs=active_ups,
                        allow_unused=True,
                    )
                else:
                    grads = (None,) * (n_leaves + n_params + len(rep_params))
                state.upstream = tuple(
                    g.detach() if g is not None else None for g in grads[:n_leaves]
                )
                state.anchors[step_idx] = None
                state.carries[step_idx] = None
                for i, g in enumerate(grads[n_leaves : n_leaves + n_params]):
                    if g is None:
                        continue
                    if acc[i] is None:
                        acc[i] = g.float() if g.numel() < limit else g
                    else:
                        acc[i].add_(g)
                for i, g in enumerate(grads[n_leaves + n_params :]):
                    if g is None:
                        continue
                    gf = g.float()
                    if rep_acc[i] is None:
                        rep_acc[i] = gf
                    else:
                        rep_acc[i].add_(gf)
                del out_tensors, grads, leaves, active_outs, active_ups
        layer_grads = {name: g for name, g in zip(names, acc, strict=True) if g is not None}
        rep_grads = {
            name: g for (name, _), g in zip(rep_items, rep_acc, strict=True) if g is not None
        }
        return layer_grads, rep_grads

    def _plan(self, kind: str, module: torch.nn.Module) -> list[Piece]:
        """Ownership: expert stacks (3-D+, leading dim >= workers) split on the
        leading axis; everything else goes whole to one owner, round-robin."""
        plan = self._plans.get(kind)
        if plan is not None:
            return plan
        plan = []
        whole = 0
        sharded = self.sharded[kind]
        master = self.store.layers[self.representatives[kind]]
        for name, parameter in module.named_parameters():
            if name in sharded:
                # Expert parallelism: each owner already holds the full
                # gradient of its own experts; pieces follow the placement.
                for owner, rows in enumerate(expert_ranges(master[name].shape[0], self.n)):
                    if rows.stop > rows.start:
                        plan.append((name, owner, rows))
                continue
            if parameter.ndim >= 3 and parameter.shape[0] >= self.n:
                bounds = torch.tensor_split(torch.arange(parameter.shape[0]), self.n)
                for owner, rows in enumerate(bounds):
                    plan.append((name, owner, slice(int(rows[0]), int(rows[-1]) + 1)))
            else:
                plan.append((name, whole % self.n, None))
                whole += 1
        self._plans[kind] = plan
        return plan

    # ================================================================ update
    def _loop_grad_dtype(self) -> torch.dtype:
        if self.options.loop_grad_dtype is not None:
            return self.options.loop_grad_dtype
        return torch.float32 if self.options.compute_dtype == torch.float32 else torch.bfloat16

    def _resolve_loop_grad_device(self) -> bool:
        if not self.is_cuda:
            return False
        mode = self.options.loop_grad_device
        if mode == "cuda":
            return True
        if mode in ("cpu", "disk"):
            return False
        if mode != "auto":
            raise ValueError(f"unknown loop_grad_device {mode!r}; expected 'auto', 'cuda', 'cpu', or 'disk'")
        shared_layers = [layer for layer, c in self.visit_count.items() if c > 1]
        if not shared_layers:
            return False
        itemsize = self._loop_grad_dtype().itemsize
        needed_per_worker = (
            sum(t.numel() * itemsize for i in shared_layers for t in self.store.layers[i].values())
            / max(1, self.n)
        )
        free_bytes, total_bytes = torch.cuda.mem_get_info(self.devices[0])
        # Keep at least 24 GiB (or 35% of VRAM) free for slots, IO, and long-context activations.
        reserve = min(24 * 2**30, int(0.35 * total_bytes))
        return needed_per_worker + reserve < free_bytes

    def _update_layer(self, step_idx: int, s: int | None, grads: list[dict[str, torch.Tensor]],
                      loss_scale: float, timer: Timer,
                      ready_events: list[torch.cuda.Event | None] | None = None) -> float | None:
        """Exchange, clip, optimise and write back one layer.

        For shared (looped) physical layers, intermediate backward visits
        accumulate reduced gradients (on GPU when VRAM headroom permits, else
        host RAM) and defer the clip, optimizer update and write-back until the
        final backward visit (``step_idx == self.first_step[layer]``).

        Runs on per-device update streams so it can overlap the next replay.
        """
        layer = self.schedule[step_idx].layer
        is_shared = self.visit_count[layer] > 1
        is_final = step_idx == self.first_step[layer]
        is_resident = layer in self.resident_modules
        kind = self.kinds[layer]
        plan_mod = self.resident_modules[layer] if is_resident else self.slots[0][s].modules[kind]
        plan = self._plan(kind, plan_mod)
        by_owner: dict[int, list[tuple[str, slice | None]]] = {o: [] for o in range(self.n)}
        for name, owner, rows in plan:
            by_owner[owner].append((name, rows))
        names = list(dict.fromkeys(name for name, _, _ in plan))
        sharded = self.sharded[kind]

        if ready_events is not None:
            for owner, ev in enumerate(ready_events):
                upd_s = self.update_streams[owner]
                if ev is not None and upd_s is not None:
                    upd_s.wait_event(ev)

        if is_shared and not is_final:
            deferred = self._deferred_grads.setdefault(layer, [{} for _ in range(self.n)])
            accum_dtype = self._loop_grad_dtype()
            # Resident looped layers ALWAYS keep their deferred gradients on device (0 host RAM!)
            on_cuda = self.loop_grads_on_cuda or is_resident
            t0 = time.perf_counter()

            def accum_owner(owner: int, target_names: list[str]) -> None:
                device = self.devices[owner]
                owner_bufs = deferred[owner]
                with device_ctx(device), stream_ctx(self.update_streams[owner]):
                    for name in target_names:
                        for piece_name, rows in by_owner[owner]:
                            if piece_name != name:
                                continue
                            if self.n == 1:
                                local = grads[0].pop(name, None)
                                if local is None:
                                    continue
                                total = local if rows is None else local[rows]
                            elif name in sharded:
                                local = grads[owner].get(name)
                                total = local.float().clone() if local is not None else None
                            else:
                                total = self.exchange.reduce(owner, name, rows, grads)
                            if total is None:
                                continue
                            pkey = (name, rows.start if rows is not None else None,
                                    rows.stop if rows is not None else None)
                            if on_cuda or not self.is_cuda:
                                existing = owner_bufs.get(pkey)
                                if existing is None:
                                    owner_bufs[pkey] = total.to(dtype=accum_dtype)
                                else:
                                    existing.add_(total.to(dtype=existing.dtype))
                            elif self.options.loop_grad_device == "disk":
                                import os
                                import tempfile

                                import numpy as np
                                spill_dir = os.path.join(tempfile.gettempdir(), "fuse_loop_grads")
                                os.makedirs(spill_dir, exist_ok=True)
                                contrib = total.to(dtype=accum_dtype).to(device="cpu").contiguous()
                                existing = owner_bufs.get(pkey)
                                if existing is None:
                                    safe = f"L{layer}_o{owner}_{abs(hash(pkey))}.bin"
                                    fpath = os.path.join(spill_dir, safe)
                                    with open(fpath, "wb") as fh:
                                        contrib.reshape(-1).view(torch.uint8).numpy().tofile(fh)
                                    owner_bufs[pkey] = (fpath, tuple(contrib.shape), contrib.dtype)
                                else:
                                    fpath, shape, dt = existing
                                    raw = torch.from_numpy(np.fromfile(fpath, dtype=np.uint8))
                                    prev_t = raw.view(dt).view(shape)
                                    acc_t = (prev_t.float() + contrib.float()).to(dt).contiguous()
                                    with open(fpath, "wb") as fh:
                                        acc_t.reshape(-1).view(torch.uint8).numpy().tofile(fh)
                                    del raw, prev_t, acc_t
                                del contrib
                            else:
                                contrib = total.to(dtype=accum_dtype).to(device="cpu")
                                existing = owner_bufs.get(pkey)
                                if existing is None:
                                    owner_bufs[pkey] = contrib
                                else:
                                    if existing.dtype == torch.float32:
                                        existing.add_(contrib)
                                    else:
                                        existing.copy_((existing.float() + contrib.float()).to(existing.dtype))
                            del total

            if self.n == 1:
                accum_owner(0, names)
                if not (self._v3_fast and on_cuda):
                    self._sync_update_streams()
            else:
                for name in names:
                    self.update_pool.map(accum_owner, [(o, [name]) for o in range(self.n)])
                    self._sync_update_streams()
                    for g in grads:
                        g.pop(name, None)
            timer.add("update_reduce", time.perf_counter() - t0)
            return None

        deferred_layer = self._deferred_grads.pop(layer, None) if is_shared else None
        t0 = time.perf_counter()
        reduced: list[list[tuple[str, slice | None, torch.Tensor]]] = [[] for _ in range(self.n)]
        precomp_rc: list[dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor]]] = [
            {} for _ in range(self.n)
        ]
        squares: list[torch.Tensor | None] = [None] * self.n
        exp_keys = self._expert_keys[kind]
        layer_active = (
            self._layer_active_experts.get(layer)
            if (
                self.options.sparse_expert_backward
                and self.ep is None
                and self.optimizer.weight_decay == 0.0
                and bool(exp_keys)
            )
            else None
        )
        # FuSE v3 fast single-GPU path: keep large grads in BF16 (no 105 GB FP32 copy!)
        # and fuse 1/loss_scale * clip_coeff directly into Triton Adafactor kernels.
        v3_fused_scale = bool(self._v3_fast and self.n == 1 and layer_active is None)

        def reduce_owner(owner: int, target_names: list[str]) -> None:
            device = self.devices[owner]
            owner_deferred = deferred_layer[owner] if deferred_layer is not None else None
            with device_ctx(device), stream_ctx(self.update_streams[owner]):
                for name in target_names:
                    for piece_name, rows in by_owner[owner]:
                        if piece_name != name:
                            continue
                        if self.n == 1:
                            local = grads[0].pop(name, None)
                            if local is None:
                                total = None
                            else:
                                part = local if rows is None else local[rows]
                                if v3_fused_scale:
                                    total = part
                                else:
                                    total = part.float() if part.dtype != torch.float32 else part
                        elif name in sharded:
                            local = grads[owner].get(name)
                            total = (local.float().clone() if local is not None else
                                     torch.zeros(self.slots[owner][s].modules[kind].get_parameter(name).shape,
                                                 dtype=torch.float32, device=device))
                        else:
                            total = self.exchange.reduce(owner, name, rows, grads)
                        pkey = (name, rows.start if rows is not None else None,
                                rows.stop if rows is not None else None)
                        prev = owner_deferred.pop(pkey, None) if owner_deferred is not None else None
                        if isinstance(prev, tuple):
                            import os

                            import numpy as np
                            fpath, shape, dt = prev
                            raw = torch.from_numpy(np.fromfile(fpath, dtype=np.uint8))
                            prev = raw.view(dt).view(shape)
                            try:
                                os.unlink(fpath)
                            except OSError:
                                pass
                        if total is None and prev is None:
                            continue
                        if v3_fused_scale:
                            if total is None:
                                total = prev.to(device=device)
                            elif prev is not None:
                                prev_d = prev.to(device=device)
                                if prev_d.dtype == total.dtype:
                                    prev_d.add_(total)
                                    total = prev_d
                                else:
                                    total = total.float()
                                    total.add_(prev_d.float())
                        else:
                            if total is None:
                                total = prev.to(device=device, dtype=torch.float32)
                            elif prev is not None:
                                total.add_(prev.to(device=device, dtype=torch.float32))
                            total.div_(loss_scale)
                        del prev
                        if (
                            v3_fused_scale
                            and total.ndim >= 2
                            and total.is_cuda
                            and self.optimizer.use_triton
                        ):
                            mr, mc, sq = rsi_kernels.row_col_sq_mean(total)
                            precomp_rc[owner][(name, rows.start if rows is not None else None)] = (mr, mc)
                        else:
                            sq = torch.linalg.vector_norm(total, 2, dtype=torch.float32).double() ** 2
                        squares[owner] = sq if squares[owner] is None else squares[owner] + sq
                        reduced[owner].append((name, rows, total))

        if self.n == 1:
            reduce_owner(0, names)
            if v3_fused_scale and is_resident:
                # Zero-sync GPU Adafactor path: 0 CPU-GPU host syncs per layer!
                # Keeps grad_norm, clip coeff, per-tensor RMS clip scale, and eff_lr on GPU.
                device = self.devices[0]
                t1 = time.perf_counter()
                clip = self.options.clip_norm
                layer_lr = self.lr * self.options.loop_lr_scale if is_shared else self.lr
                eps = self.optimizer.eps
                u_clip = self.optimizer.update_clip
                decay_rate = self.optimizer.decay_rate
                wd = self.optimizer.weight_decay
                params = dict(self.resident_modules[layer].named_parameters())
                with device_ctx(device), stream_ctx(self.update_streams[0]):
                    sq0 = squares[0] if squares[0] is not None else torch.zeros((), dtype=torch.float64, device=device)
                    grad_norm_t = sq0.sqrt() / loss_scale
                    if clip > 0:
                        coeff_t = (clip / (grad_norm_t + 1e-6)).clamp(max=1.0)
                    else:
                        coeff_t = torch.ones((), dtype=torch.float64, device=device)
                    g_scale_t = (coeff_t / loss_scale).to(torch.float32)
                    g_scale_sq_t = g_scale_t * g_scale_t
                    g_scale_f64 = coeff_t / loss_scale
                    items = reduced[0]
                    reduced[0] = []
                    for name, rows, g in items:
                        if self.options.freeze_routers and _is_router_param(name):
                            continue
                        key = ((layer, name), rows.start if rows is not None else 0)
                        local = rows is None or name in sharded
                        view = params[name].data if local else params[name].data[rows]
                        state = self.optimizer.state.get(key)
                        if state is None:
                            state = self.optimizer.state[key] = self.optimizer._init_state(g)
                        state["step"] += 1
                        beta2 = 1.0 - state["step"] ** -decay_rate
                        one_m_b2 = 1.0 - beta2
                        sr = self.optimizer.stochastic_rounding and view.dtype == torch.bfloat16
                        if g.ndim >= 2 and self.optimizer._triton(g) and view.is_contiguous():
                            vr, vc = state["vr"], state["vc"]
                            rc_pair = precomp_rc[0].pop((name, rows.start if rows is not None else None), None)
                            if rc_pair is not None:
                                raw_mr, raw_mc = rc_pair
                                vr.mul_(beta2).add_(raw_mr * g_scale_sq_t + eps, alpha=one_m_b2)
                                vc.mul_(beta2).add_(raw_mc * g_scale_sq_t + eps, alpha=one_m_b2)
                            else:
                                # Fallback should not occur on CUDA Triton path
                                gc = g.contiguous()
                                mr_f, mc_f, _ = rsi_kernels.row_col_sq_mean(gc)
                                vr.mul_(beta2).add_(mr_f * g_scale_sq_t + eps, alpha=one_m_b2)
                                vc.mul_(beta2).add_(mc_f * g_scale_sq_t + eps, alpha=one_m_b2)
                            sq_sum_t = rsi_kernels.normalized_square_sum_rsi_t(g, vr, vc, eps, g_scale_t)
                            rms_t = (sq_sum_t.double() / max(1, g.numel())).sqrt() + eps
                            scale_t = (rms_t / u_clip).clamp(min=1.0)
                            eff_lr_t = (layer_lr * g_scale_f64 / scale_t).to(torch.float32)
                            rsi_kernels.apply_factored_update_rsi_v3_t_(
                                view, g, vr, vc, eff_lr_t, layer_lr, wd, 0.0, eps, stochastic=sr
                            )
                        else:
                            gf = g.float() * g_scale_t
                            if g.ndim >= 2:
                                vr, vc = state["vr"], state["vc"]
                                g2 = gf.square().add_(eps)
                                vr.mul_(beta2).add_(g2.mean(dim=-1), alpha=one_m_b2)
                                vc.mul_(beta2).add_(g2.mean(dim=-2), alpha=one_m_b2)
                                u = gf / self.optimizer._denom(vr, vc)
                            else:
                                v = state["v"].mul_(beta2).add_(gf.square().add_(eps), alpha=one_m_b2)
                                u = gf / (v.sqrt() + eps)
                            rms_t = (u.double().square().sum() / max(1, g.numel())).sqrt() + eps
                            scale_t = (rms_t / u_clip).clamp(min=1.0).to(torch.float32)
                            u.div_(scale_t)
                            self.optimizer._write(view, u, layer_lr, sr)
                        del g
                    done_ev = torch.cuda.Event()
                    done_ev.record(self.update_streams[0])
                t2 = time.perf_counter()
                timer.add("update_reduce", t1 - t0)
                timer.add("update_apply", t2 - t1)
                return (grad_norm_t, done_ev)
            if v3_fused_scale:
                with device_ctx(self.devices[0]), stream_ctx(self.update_streams[0]):
                    raw_sq = float(squares[0]) if squares[0] is not None else 0.0
                grad_norm = math.sqrt(raw_sq) / loss_scale
            else:
                self._sync_update_streams()
                grad_norm = math.sqrt(sum(float(sq) for sq in squares if sq is not None))
        else:
            for name in names:
                self.update_pool.map(reduce_owner, [(o, [name]) for o in range(self.n)])
                self._sync_update_streams()
                for g in grads:
                    g.pop(name, None)  # free the source gradients as soon as they are summed
            grad_norm = math.sqrt(sum(float(sq) for sq in squares if sq is not None))
        t1 = time.perf_counter()

        clip = self.options.clip_norm
        coefficient = min(1.0, clip / (grad_norm + 1e-6)) if clip > 0 else 1.0
        g_scale = (coefficient / loss_scale) if v3_fused_scale else 1.0

        fp8_layer_keys = (
            set(self.store.fp8_shadow.get(layer, ()))
            if (not is_resident and self.options.weight_stream == "fp8")
            else set()
        )

        def _active_local_for(name: str, rows: slice | None, leading_dim: int) -> torch.Tensor | None:
            if layer_active is None or name not in exp_keys:
                return None
            if rows is None:
                if layer_active.numel() >= leading_dim:
                    return None
                return layer_active
            in_slice = layer_active[(layer_active >= rows.start) & (layer_active < rows.stop)] - rows.start
            if in_slice.numel() >= leading_dim:
                return None
            return in_slice

        def stats_owner(owner: int):
            out = []
            with device_ctx(self.devices[owner]), stream_ctx(self.update_streams[owner]):
                for name, rows, g in reduced[owner]:
                    if self.options.freeze_routers and _is_router_param(name):
                        continue
                    if not v3_fused_scale and coefficient != 1.0:
                        g.mul_(coefficient)
                    key = ((layer, name), rows.start if rows is not None else 0)
                    act_local = _active_local_for(name, rows, g.shape[0])
                    if act_local is not None:
                        sq_sum = self.optimizer.stats_tensor_sparse(key, g, act_local)
                    else:
                        rc_pair = precomp_rc[owner].pop((name, rows.start if rows is not None else None), None)
                        sq_sum = self.optimizer.stats_tensor(
                            key, g, grad_scale=g_scale, precomputed_rc=rc_pair
                        )
                    out.append((name, sq_sum, g.numel()))
                values = torch.stack([v for _, v, _ in out]).tolist() if out else []
            return [(name, value, numel) for (name, _, numel), value in zip(out, values, strict=True)]

        sums: dict[str, list[float]] = {}
        for owner_stats in self.update_pool.map(stats_owner, [(o,) for o in range(self.n)]):
            for name, square_sum, numel in owner_stats:
                agg = sums.setdefault(name, [0.0, 0])
                agg[0] += square_sum
                agg[1] += numel
        scales = {name: self.optimizer.clip_scale(v[0], int(v[1])) for name, v in sums.items()}
        t2 = time.perf_counter()

        layer_lr = self.lr * self.options.loop_lr_scale if is_shared else self.lr
        has_pinned_non_exp = (not is_resident) and (layer in self.pinned_non_expert_params[0])

        def apply_owner(owner: int) -> None:
            device = self.devices[owner]
            if is_resident:
                slot = None
                params = dict(self.resident_modules[layer].named_parameters())
            else:
                assert s is not None
                slot = self.slots[owner][s]
                if layer in self.pinned_non_expert_params[owner]:
                    slot.bind_pinned(
                        kind,
                        self.pinned_non_expert_params[owner][layer],
                        self.pinned_non_expert_buffers[owner].get(layer),
                    )
                params = dict(slot.modules[kind].named_parameters())
            master = self.store.layers[layer]
            non_blocking = self.store.layer_pinned(layer) and self.is_cuda
            h2d_extra_bytes = 0
            d2h_bytes = 0
            d2h_calls = 0
            writeback_items: list[tuple[str, slice | None, torch.Tensor | None]] = []

            with device_ctx(device), stream_ctx(self.update_streams[owner]):
                for name, rows, g in reduced[owner]:
                    if self.options.freeze_routers and _is_router_param(name):
                        continue
                    key = ((layer, name), rows.start if rows is not None else 0)
                    local = rows is None or name in sharded
                    act_local = _active_local_for(name, rows, g.shape[0])

                    # Optimization 5: FP8 weight streaming applies exact Triton/GPU Adafactor
                    # updates to the intact BF16/FP32 master, writes it back, and re-quantizes
                    # the FP8 shadow ON GPU (microseconds instead of CPU quantization!).
                    if name in fp8_layer_keys:
                        target = master[name] if rows is None else master[name][rows]
                        view = params[name].data if local else params[name].data[rows]
                        if act_local is not None:
                            if act_local.numel() > 0:
                                idx_cpu = act_local.to(device=target.device, dtype=torch.long)
                                idx_dev = act_local.to(device=device, dtype=torch.long)
                                master_act = target.index_select(0, idx_cpu).to(
                                    device=device, non_blocking=non_blocking
                                )
                                h2d_extra_bytes += master_act.numel() * master_act.element_size()
                                d2h_calls += 1
                                view.index_copy_(0, idx_dev, master_act)
                                self.optimizer.apply_sparse(
                                    key, view, g, scales[name], act_local, lr=layer_lr
                                )
                                upd_act = view.index_select(0, idx_dev)
                                target.index_copy_(
                                    0, idx_cpu, upd_act.to(device=target.device, non_blocking=non_blocking)
                                )
                                d2h_bytes += upd_act.numel() * upd_act.element_size()
                                d2h_calls += 1
                                self.store.update_fp8_shadow_from_device(
                                    layer, name, view, rows=rows, active_indices=act_local,
                                    non_blocking=non_blocking,
                                )
                        else:
                            # Load intact BF16/FP32 master into GPU slot, apply fused GPU Adafactor,
                            # write back master, and quantize FP8 shadow on GPU!
                            view.copy_(target, non_blocking=non_blocking)
                            h2d_extra_bytes += target.numel() * target.element_size()
                            d2h_calls += 1
                            self.optimizer.apply(key, view, g, scales[name], lr=layer_lr, grad_scale=g_scale)
                            target.copy_(view, non_blocking=non_blocking)
                            d2h_bytes += view.numel() * view.element_size()
                            d2h_calls += 1
                            self.store.update_fp8_shadow_from_device(
                                layer, name, view, rows=rows, non_blocking=non_blocking
                            )
                        continue

                    view = params[name].data if local else params[name].data[rows]
                    if act_local is not None:
                        self.optimizer.apply_sparse(
                            key, view, g, scales[name], act_local, lr=layer_lr
                        )
                    else:
                        self.optimizer.apply(key, view, g, scales[name], lr=layer_lr, grad_scale=g_scale)

                    if is_resident:
                        continue
                    # Optimization 3: non-expert tensors live pinned on device; skip D2H on 1w!
                    if has_pinned_non_exp and name not in exp_keys:
                        if self.n > 1:
                            # Sync updated non-expert parameter slice to peers' pinned copies.
                            for peer in range(self.n):
                                if peer != owner:
                                    peer_dst = self.pinned_non_expert_params[peer][layer][name].data
                                    if rows is not None:
                                        peer_dst = peer_dst[rows]
                                    peer_dst.copy_(view, non_blocking=self.is_cuda)
                        continue
                    writeback_items.append((name, rows, act_local))

                if not is_resident and writeback_items:
                    copy_stream = self.copy_streams[owner]
                    if copy_stream is not None:
                        copy_stream.wait_stream(torch.cuda.current_stream(device))
                    # Optimization 2: single bulk D2H DMA burst when writing back the full flat span!
                    assert slot is not None
                    wb_keys = {name for name, _, _ in writeback_items}
                    any_sparse = any(act is not None for _, _, act in writeback_items)
                    span = slot.flat_spans.get(kind)
                    host_buf = self.store.buffers[layer] if layer < len(self.store.buffers) else None
                    streamed_set = slot.streamed_keys.get(kind, set(slot.views(kind)))
                    expected_wb_params = {
                        n for n, _ in slot.modules[kind].named_parameters() if n in streamed_set
                    }
                    can_flat_d2h = (
                        self.n == 1
                        and not any_sparse
                        and not self.options.freeze_routers
                        and span is not None
                        and slot.flat_buf is not None
                        and host_buf is not None
                        and wb_keys == expected_wb_params
                        and self.store.contiguous_span(layer, streamed_set) == span
                    )
                    with stream_ctx(copy_stream):
                        if can_flat_d2h:
                            assert span is not None and slot.flat_buf is not None and host_buf is not None
                            nbytes = span[1] - span[0]
                            host_buf.bytes[span[0] : span[1]].copy_(
                                slot.flat_buf[:nbytes], non_blocking=non_blocking
                            )
                            d2h_bytes += nbytes
                            d2h_calls += 1
                        else:
                            for name, rows, act_local in writeback_items:
                                local = rows is None or name in sharded
                                source = params[name].data if local else params[name].data[rows]
                                target = master[name] if rows is None else master[name][rows]
                                if act_local is not None:
                                    if act_local.numel() == 0:
                                        continue
                                    idx_dev = act_local.to(device=source.device, dtype=torch.long)
                                    idx_cpu = act_local.to(device=target.device, dtype=torch.long)
                                    sub = source.index_select(0, idx_dev).to(
                                        device=target.device, non_blocking=non_blocking
                                    )
                                    target.index_copy_(0, idx_cpu, sub)
                                    d2h_bytes += sub.numel() * sub.element_size()
                                    d2h_calls += 1
                                else:
                                    target.copy_(source, non_blocking=non_blocking)
                                    d2h_bytes += source.numel() * source.element_size()
                                    d2h_calls += 1
            if h2d_extra_bytes or d2h_bytes or d2h_calls:
                self._record_transfer(
                    h2d_bytes=h2d_extra_bytes, d2h_bytes=d2h_bytes, dma_calls=d2h_calls
                )
            reduced[owner] = []

        self.update_pool.map(apply_owner, [(o,) for o in range(self.n)])
        if not (self._v3_fast and is_resident):
            self._sync_update_streams()
        t3 = time.perf_counter()
        timer.add("update_reduce", t1 - t0)
        timer.add("update_stats", t2 - t1)
        timer.add("update_apply", t3 - t2)
        return grad_norm

    def _sync_update_streams(self) -> None:
        if not self.is_cuda:
            return
        for d, stream in enumerate(self.update_streams):
            stream.synchronize()
            self.exchange.synchronize(d)

    def _fold_rep_grads(
        self, rep_grads_list: list[dict[str, torch.Tensor]], acc: dict[str, torch.Tensor]
    ) -> None:
        for rep_grads in rep_grads_list:
            for name, g in rep_grads.items():
                g = g.to(self.io_device)
                acc[name] = g if name not in acc else acc[name].add_(g)

    def _layers_serial(self, states, loss_scale, grad_norms, step_io_grads, timer) -> None:
        # The forward leaves the last two non-resident scheduled layers in the two slots,
        # unchanged, so the replay starts without reloading them.
        last_step = len(self.schedule) - 1
        last_spos = len(self._stream_steps) - 1
        for step_idx in range(last_step, -1, -1):
            s = self._step_slot.get(step_idx)
            spos = self._stream_pos.get(step_idx)

            def replay(d: int, step_idx: int = step_idx, s: int | None = s, spos: int | None = spos):
                if spos is not None and 1 <= spos < last_spos:
                    prev_step = self._stream_steps[spos - 1]
                    prev_layer = self.schedule[prev_step].layer
                    prev_kind = self.kinds[prev_layer]
                    assert s is not None
                    b, c = load_layer(
                        self.slots[d][1 - s],
                        prev_kind,
                        prev_layer,
                        self.store,
                        self.copy_streams[d],
                        self.devices[d],
                        only_keys=self._stream_keys_for_layer(prev_layer),
                        active_experts=self._backward_load_active_experts(d, prev_step),
                        expert_keys=self._expert_keys[prev_kind],
                        weight_stream=self.options.weight_stream,
                    )
                    self._record_transfer(h2d_bytes=b, dma_calls=c)
                return self._replay(d, s, step_idx, states[d])

            with timer("replay"):
                results = self._map(replay, [(d,) for d in range(self.n)])
                synchronize(self.devices)
            grads = [r[0] for r in results]
            self._fold_rep_grads([r[1] for r in results], step_io_grads)
            with timer("update"):
                norm = self._update_layer(step_idx, s, grads, loss_scale, timer)
                if isinstance(norm, tuple):
                    self._sync_update_streams()
                    grad_norms[self.schedule[step_idx].layer] = float(norm[0])
                elif norm is not None:
                    grad_norms[self.schedule[step_idx].layer] = norm
            del grads, results

    def _layers_overlapped(self, states, loss_scale, grad_norms, step_io_grads, timer) -> None:
        """Update step T on the update streams while step T-1 replays.

        Non-resident steps alternate cleanly between slots 0 and 1; resident
        layers skip slot transfers entirely.
        """
        last_step = len(self.schedule) - 1
        max_in_flight = 2 if (self._v3_fast and not self._stream_steps) else 1
        pending_q: deque[tuple[int, Future]] = deque()
        gpu_done_evs: deque[torch.cuda.Event] = deque()
        deferred_norm_ts: list[tuple[int, torch.Tensor]] = []
        try:
            for step_idx in range(last_step, -1, -1):
                s = self._step_slot.get(step_idx)
                spos = self._stream_pos.get(step_idx)
                with timer("replay"):
                    results = self._map(
                        lambda d, step_idx=step_idx, s=s: self._replay(d, s, step_idx, states[d]),
                        [(d,) for d in range(self.n)],
                    )
                    if not self._v3_fast:
                        for device in self.devices:
                            if device.type == "cuda":
                                torch.cuda.current_stream(device).synchronize()
                grads = [r[0] for r in results]
                ready_events: list[torch.cuda.Event | None] | None = None
                if self._v3_fast:
                    ready_events = []
                    for d, device in enumerate(self.devices):
                        if device.type == "cuda":
                            ev = torch.cuda.Event()
                            ev.record(torch.cuda.current_stream(device))
                            ready_events.append(ev)
                            upd_s = self.update_streams[d]
                            if upd_s is not None:
                                for g in grads[d].values():
                                    g.record_stream(upd_s)
                        else:
                            ready_events.append(None)
                self._fold_rep_grads([r[1] for r in results], step_io_grads)
                # Pace GPU-queued layer updates so grads never pile up in VRAM while keeping
                # zero per-layer CPU-GPU sync stalls (event from 3-4 layers ago is already done!).
                cur_max_flight = (
                    4 if (self._v3_fast and not self._stream_steps and not self._deferred_grads)
                    else max_in_flight
                )
                with timer("update_wait"):
                    while len(pending_q) >= cur_max_flight:
                        done_step, future = pending_q.popleft()
                        res = future.result()
                        if isinstance(res, tuple):
                            norm_t, done_ev = res
                            deferred_norm_ts.append((self.schedule[done_step].layer, norm_t))
                            gpu_done_evs.append(done_ev)
                        elif res is not None:
                            grad_norms[self.schedule[done_step].layer] = res
                    while len(gpu_done_evs) >= cur_max_flight:
                        gpu_done_evs.popleft().synchronize()
                prefetch_step = (
                    self._stream_steps[spos - 2]
                    if spos is not None and spos >= 2
                    else None
                )
                pending_q.append((step_idx, self.driver.submit(
                    self._update_with_prefetch, step_idx, s, grads, loss_scale, prefetch_step, timer, ready_events
                )))
                del grads, results
            with timer("update_wait"):
                while pending_q:
                    done_step, future = pending_q.popleft()
                    res = future.result()
                    if isinstance(res, tuple):
                        norm_t, done_ev = res
                        deferred_norm_ts.append((self.schedule[done_step].layer, norm_t))
                        gpu_done_evs.append(done_ev)
                    elif res is not None:
                        grad_norms[self.schedule[done_step].layer] = res
                if deferred_norm_ts:
                    self._sync_update_streams()
                    vals = torch.stack([t for _, t in deferred_norm_ts]).tolist()
                    for (lyr, _), v in zip(deferred_norm_ts, vals, strict=True):
                        grad_norms[lyr] = float(v)
        except BaseException:
            while pending_q:
                _, fut = pending_q.popleft()
                try:
                    fut.result()
                except BaseException:
                    pass
            raise

    def _update_with_prefetch(
        self, step_idx, s, grads, loss_scale, prefetch_step, timer,
        ready_events: list[torch.cuda.Event | None] | None = None,
    ) -> float | None:
        norm = self._update_layer(step_idx, s, grads, loss_scale, timer, ready_events=ready_events)
        if prefetch_step is not None:
            prefetch_layer = self.schedule[prefetch_step].layer
            prefetch_kind = self.kinds[prefetch_layer]
            assert s is not None

            def load(d: int) -> None:
                with device_ctx(self.devices[d]), stream_ctx(self.update_streams[d]):
                    b, c = load_layer(
                        self.slots[d][s],
                        prefetch_kind,
                        prefetch_layer,
                        self.store,
                        self.copy_streams[d],
                        self.devices[d],
                        only_keys=self._stream_keys_for_layer(prefetch_layer),
                        active_experts=self._backward_load_active_experts(d, prefetch_step),
                        expert_keys=self._expert_keys[prefetch_kind],
                        weight_stream=self.options.weight_stream,
                    )
                    self._record_transfer(h2d_bytes=b, dma_calls=c)

            self.update_pool.map(load, [(d,) for d in range(self.n)])
        return norm

    # ============================================================ io update
    def _io_update(self, states, head_grads, norm_grads, loss_scale) -> float:
        io_grads: dict[str, torch.Tensor] = {}
        embed_name, head_name = self._embed_and_head_names()
        device = self.io_device
        embed_grad = torch.zeros_like(self.io_masters[embed_name])
        for d, dev_states in enumerate(states):
            replica = self.replicas[d]
            with device_ctx(self.devices[d]):
                for state in dev_states:
                    assert state.upstream is not None
                    upstream = state.upstream
                    if state.visual_mask is not None and upstream[0] is not None:
                        vm = state.visual_mask.to(device=upstream[0].device)
                        upstream = (upstream[0].masked_fill(vm.unsqueeze(-1), 0.0), *upstream[1:])
                    up, extra_io = self.adapter.embed_backward(replica, state.input_ids, upstream)
                    up = up.to(device)
                    flat_ids = state.input_ids.reshape(-1).to(device)
                    flat_up = up.reshape(-1, up.shape[-1]).float()
                    if state.visual_mask is not None:
                        text_mask = (~state.visual_mask).reshape(-1).to(device)
                        if text_mask.any():
                            embed_grad.index_add_(0, flat_ids[text_mask], flat_up[text_mask])
                    else:
                        embed_grad.index_add_(0, flat_ids, flat_up)
                    for name, g in extra_io.items():
                        g = g.to(device)
                        norm_grads[name] = g if name not in norm_grads else norm_grads[name].add_(g)
                    state.upstream = None
        padding_idx = self.adapter.embedding_padding_idx()
        if padding_idx is not None:
            embed_grad[padding_idx].zero_()
        io_grads[embed_name] = embed_grad
        head_total = None
        for hg in head_grads:
            if hg is not None:
                hg = hg.to(device)
                head_total = hg if head_total is None else head_total.add_(hg)
        if head_name == embed_name:
            io_grads[embed_name].add_(head_total)
        else:
            io_grads[head_name] = head_total
        for name, g in norm_grads.items():
            io_grads[name] = g
        names = list(self.io_masters)
        grads = [io_grads[name].div_(loss_scale) for name in names]
        # One host sync for all IO tensors; combine in FP64 like the per-layer norm.
        norm = float(torch.stack([torch.linalg.vector_norm(g, 2, dtype=torch.float32).double()
                                  for g in grads]).square().sum().sqrt()) if grads else 0.0
        clip = self.options.clip_norm
        coefficient = min(1.0, clip / (norm + 1e-6)) if clip > 0 else 1.0
        with device_ctx(device):
            for name, g in zip(names, grads, strict=True):
                if coefficient != 1.0:
                    g.mul_(coefficient)
                key = (("io", name), 0)
                scale = self.optimizer.clip_scale(self.optimizer.stats(key, g), g.numel())
                self.optimizer.apply(key, self.io_masters[name], g, scale)
        for replica in self.replicas:
            self.adapter.refresh_replica(replica, self.io_masters)
        return norm

    def _embed_and_head_names(self) -> tuple[str, str]:
        embed_param = self.adapter.embedding_parameter()
        head_param = self.adapter.head_parameter()
        embed = head = None
        for name, parameter in self.adapter.io_parameters():
            if parameter is embed_param:
                embed = name
            if parameter is head_param:
                head = name
        if embed is None:
            raise RuntimeError("adapter did not list the embedding among its IO parameters")
        return embed, head or embed

    def _reset_peaks(self) -> None:
        if self.is_cuda:
            for device in unique_devices(self.devices):
                torch.cuda.reset_peak_memory_stats(device)


def _supervised_valid(
    labels: torch.Tensor, position_ids: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(valid_flat_indices, valid_targets)`` for shifted labels ``labels[:, 1:]``.

    When ``position_ids`` is given (packed rows), any boundary where
    ``position_ids[:, 1:] != position_ids[:, :-1] + 1`` is masked out so
    cross-document next-token loss can never leak.
    """
    targets_all = labels[:, 1:].reshape(-1)
    mask = targets_all.ne(-100)
    if position_ids is not None:
        same_doc = (position_ids[:, 1:] == (position_ids[:, :-1] + 1)).reshape(-1).to(mask.device)
        mask = mask & same_doc
    valid = mask.nonzero(as_tuple=False).flatten()
    return valid, targets_all.index_select(0, valid)


def _select_per_token(
    tensor: torch.Tensor,
    valid: torch.Tensor,
    rows: int,
    width: int,
    *,
    device: torch.device,
    allow_row_broadcast: bool,
) -> torch.Tensor:
    """Gather supervised-token values from a ``[rows, width]``, ``[rows]`` or ``[N_sup]`` tensor."""
    t = tensor.to(device=device, dtype=torch.float32)
    if t.ndim == 2 and tuple(t.shape) == (rows, width):
        return t[:, 1:].reshape(-1).index_select(0, valid)
    if t.ndim == 1:
        if allow_row_broadcast and t.shape[0] == rows:
            expanded = t.unsqueeze(1).expand(rows, width - 1).reshape(-1)
            return expanded.index_select(0, valid)
        if not allow_row_broadcast and t.shape[0] == int(valid.numel()):
            return t
        if allow_row_broadcast and t.shape[0] == int(valid.numel()):
            return t
    raise ValueError(
        f"expected tensor of shape ({rows}, {width})"
        f"{f', ({rows},)' if allow_row_broadcast else f' or ({int(valid.numel())},)'}, got {tuple(t.shape)}"
    )


def _supervised(
    hidden: torch.Tensor, labels: torch.Tensor, position_ids: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    flat = hidden[:, :-1].reshape(-1, hidden.shape[-1])
    valid, targets = _supervised_valid(labels.to(flat.device), position_ids)
    return flat.index_select(0, valid), targets


def _guard_grouped_mm(device: torch.device) -> str:
    """Check that the native grouped GEMM runs (forward and backward) on ``device``.

    PyTorch 2.8 exposes ``grouped_mm`` on Blackwell (SM120) but its kernel only
    accepts SM90 and raises at run time; later releases add other
    architectures. Probe once with a tiny problem instead of trusting the
    version string, and when it fails route transformers' MoE experts to their
    reference path. Returns ``"native"``, ``"fallback"`` or ``"absent"``.
    """
    fn = getattr(torch.nn.functional, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
    if fn is None:
        return "absent"
    try:
        with torch.device(device):
            x = torch.randn(32, 64, dtype=torch.bfloat16, requires_grad=True)
            w = torch.randn(2, 64, 64, dtype=torch.bfloat16, requires_grad=True)
            offs = torch.tensor([16, 32], dtype=torch.int32)
            fn(x, w, offs=offs).float().sum().backward()
        torch.cuda.synchronize(device)
        return "native"
    except RuntimeError:
        from ..weights.store import _clear_cuda_error
        _clear_cuda_error()
    try:
        import transformers.integrations.moe as moe
    except ImportError:  # pragma: no cover
        return "fallback"
    if hasattr(moe, "_can_use_grouped_mm"):
        moe._can_use_grouped_mm = lambda *_args, **_kwargs: False
    return "fallback"
