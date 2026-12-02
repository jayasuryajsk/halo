"""The FuSE cost model: will a config fit, how much data moves, how long a step takes.

Inputs are four plain records: the machine (:class:`Hardware`, from the probe or a
preset), the model (:class:`ModelProfile`, from :mod:`fuse.tune.profile`), the data
(:class:`Workload`) and the settings being judged (:class:`Candidate`).
:class:`Calibration` holds every fudge factor in one place; trial steps fit it.
Everything is per GPU per optimizer step unless named otherwise, in bytes,
seconds and FLOPs. No torch.

Timing
------
A step is: forward sweep over the layers, the head, the replay sweep
(recompute, backward and update, one layer at a time), then the embedding/head
update. One layer is prefetched while the previous one computes, so a layer's
transfers can hide only behind that same layer's compute::

    t_layer = max(compute, inbound / B_in, outbound / B_out) + overhead

Expert parallel moves tokens to the GPU that owns each expert. Inside an MoE
layer dispatch -> expert GEMMs -> combine depend on each other, so the all-to-all
time ``A`` adds to compute unless the chunk is cut into ``s`` pieces and piece
i+1 is dispatched while piece i computes::

    serial:     compute = C_other + A + C_expert
    pipelined:  compute = C_other + max(C_expert, A) + min(C_expert, A) / s

Efficiency
----------
``mfu`` is useful model FLOPs (6 x active parameters per supervised token;
recompute, padding, prompt tokens and attention scores count as overhead)
divided by the machine's peak, so it compares modes and machines.
``bottleneck`` names the resource that bounded the most layer time.
``mode_efficiency`` (secondary) is the step time this mode would reach with
perfect overlap and peak kernels, divided by the predicted step time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

GB = 1e9
GIB = 2**30


# ===================================================================== inputs
@dataclass(frozen=True)
class Hardware:
    name: str
    n_gpus: int
    vram_bytes: float          # per GPU, total as the driver reports it
    ram_bytes: float           # host
    peak_flops: float          # dense BF16 per GPU
    h2d_bps: float             # host->GPU per GPU while every GPU copies at once
    d2h_bps: float             # GPU->host per GPU while every GPU copies at once
    p2p_bps: float             # GPU->GPU per GPU during an all-to-all (0: none)
    disk_bps: float = 1 * GB   # checkpoint write
    usd_per_hour: float = 0.0
    h2d_alone_bps: float | None = None


@dataclass(frozen=True)
class LayerProfile:
    kind: str                  # e.g. "dsa/sparse"
    non_expert_params: int     # attention, dense MLP, shared experts, router, norms
    expert_params: int         # routed experts (all of them)
    n_experts: int = 0
    top_k: int = 0
    attn_class: str = "attention"   # attention | dsa | kda
    attn_flops_per_key: float = 0.0  # per query per key seen (QK^T + AV, indexer)
    attn_key_cap: int | None = None  # DSA top-k / sliding window
    act_bytes_per_token: float = 0.0  # activations forward+backward keeps (BF16)
    attn_heads: int = 0
    kda_flops_per_token: float = 0.0  # linear-attention recurrence

    @property
    def expert_each(self) -> float:
        return self.expert_params / self.n_experts if self.n_experts else 0.0

    @property
    def is_moe(self) -> bool:
        return self.expert_params > 0

    @property
    def active_params(self) -> float:
        return self.non_expert_params + self.top_k * self.expert_each


@dataclass(frozen=True)
class ModelProfile:
    name: str
    layers: tuple[LayerProfile, ...]
    hidden: int
    streams: int               # hyper-connection streams (1 for ordinary models)
    vocab: int
    embed_params: int
    head_params: int           # 0 when tied to the embedding
    bytes_per_param: int = 2   # BF16 masters

    @property
    def decoder_params(self) -> int:
        return sum(lp.non_expert_params + lp.expert_params for lp in self.layers)

    @property
    def expert_params(self) -> int:
        return sum(lp.expert_params for lp in self.layers)

    @property
    def io_params(self) -> int:
        return self.embed_params + self.head_params

    @property
    def total_params(self) -> int:
        return self.decoder_params + self.io_params

    @property
    def active_params_per_token(self) -> float:
        head = self.head_params or self.embed_params
        return sum(lp.active_params for lp in self.layers) + head


@dataclass(frozen=True)
class Workload:
    tokens_per_step: int       # input tokens including padding
    chunk_tokens: int
    row_width: int             # typical row width (keys a query can see)
    pad_fraction: float = 0.0
    supervised_fraction: float = 1.0  # of the real (non-padding) tokens

    @property
    def real_tokens(self) -> float:
        return self.tokens_per_step * (1 - self.pad_fraction)

    @property
    def supervised_tokens(self) -> float:
        return self.real_tokens * self.supervised_fraction


@dataclass(frozen=True)
class Candidate:
    mode: str = "dp"           # dp | expert_parallel
    exchange: str = "bf16"     # bf16 | fp8 (lossy)
    overlap: bool = True
    attention: str = "eager"   # eager | sdpa | flash
    resident_fraction: float = 0.0   # expert_parallel: share of owned experts kept in VRAM
    a2a: str = "serial"        # serial | pipelined
    a2a_splits: int = 4
    saved_inputs: str = "off"  # off | vram | host (expert_parallel replay without re-dispatch)
    capture: str = "host"      # where anchors live
    train_io: bool = True

    @property
    def lossy(self) -> bool:
        return self.exchange == "fp8"


@dataclass(frozen=True)
class Calibration:
    """Every tunable constant. Priors until trial steps fit them."""

    eta: dict[str, float] = field(default_factory=lambda: {
        "dense": 0.60, "grouped": 0.45, "head": 0.60,
        "attention_eager": 0.15, "attention": 0.40, "dsa": 0.15, "kda": 0.20})
    transfer_efficiency: float = 0.90   # achieved / probed bandwidth
    act_multiplier: float = 1.0
    score_bytes: float = 4.0            # eager attention keeps FP32 scores
    expert_skew: float = 1.0            # busiest expert owner / mean
    grad_buffer_factor: float = 1.0     # dp: in-flight gradient bytes / layer bytes
    layer_overhead_s: float = 0.003     # launches, syncs, barrier per layer per sweep
    update_s_per_gb: float = 0.01       # optimizer apply, memory bound
    ctx_bytes: float = 3 * GB
    vram_margin: float = 0.10
    ram_margin: float = 0.10            # host RAM does not fragment like VRAM
    host_overhead_bytes: float = 20 * GB
    fp8_bytes: float = 1.03             # per element incl. per-row scales


# ==================================================================== outputs
@dataclass
class Prediction:
    candidate: Candidate
    workload: Workload
    step_s: float
    phases_s: dict[str, float]
    resource_s: dict[str, float]        # busy time per resource, summed over layers
    bound_s: dict[str, float]           # layer time each resource was the max term for
    traffic_bytes: dict[str, float]     # per GPU per step
    vram_bytes: dict[str, float]        # GPU 0 breakdown
    ram_bytes: dict[str, float]
    fits_vram: bool
    fits_ram: bool
    useful_tok_s: float
    mfu: float
    mfu_all_tokens: float               # same, counting every non-padding token as useful
    mode_efficiency: float
    bottleneck: str
    usd_per_m_tokens: float | None = None

    @property
    def fits(self) -> bool:
        return self.fits_vram and self.fits_ram

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.candidate.mode, "a2a": self.candidate.a2a,
            "tokens_per_step": self.workload.tokens_per_step,
            "chunk_tokens": self.workload.chunk_tokens,
            "step_s": round(self.step_s, 2),
            "useful_tok_s": round(self.useful_tok_s, 1),
            "mfu": round(self.mfu, 3),
            "mfu_all_tokens": round(self.mfu_all_tokens, 3),
            "bottleneck": self.bottleneck,
            "mode_efficiency": round(self.mode_efficiency, 3),
            "fits": self.fits,
            "vram_gb": round(sum(self.vram_bytes.values()) / GB, 1),
            "ram_gb": round(sum(self.ram_bytes.values()) / GB, 1),
            "traffic_gb": {k: round(v / GB, 1) for k, v in self.traffic_bytes.items()},
            "phases_s": {k: round(v, 2) for k, v in self.phases_s.items()},
        }


RESOURCES = {"compute": "compute", "h2d": "host→GPU transfer", "d2h": "GPU→host transfer",
             "p2p": "GPU↔GPU transfer", "a2a": "token all-to-all (serial)"}


# ================================================================ components
def distinct_remote_gpus(n: int, k: int) -> float:
    """Expected number of other GPUs a token's ``k`` experts live on (uniform)."""
    if n <= 1 or k <= 0:
        return 0.0
    return (n - 1) * (1 - (1 - 1 / n) ** k)


def keys_per_query(layer: LayerProfile, attention: str, width: int) -> float:
    """Keys each query is scored against. Eager attention computes the whole
    square and masks it; fused kernels skip the masked half (and DSA kernels
    look only at the top-k)."""
    if layer.attn_class == "kda":
        return 0.0
    if attention == "eager":
        return float(width)
    keys = width / 2
    return min(keys, layer.attn_key_cap) if layer.attn_key_cap else keys


def _attn_class(layer: LayerProfile, attention: str) -> str:
    if layer.attn_class == "dsa":
        return "dsa" if attention == "eager" else "attention"
    return "attention_eager" if attention == "eager" else "attention"


def forward_flops(layer: LayerProfile, cand: Candidate, tokens: float, real: float,
                  width: int, n: int, skew: float) -> dict[str, float]:
    """Forward FLOPs on one GPU for ``tokens`` input tokens (``real`` of them
    not padding), split by kernel class."""
    out = {"dense": 2.0 * layer.non_expert_params * tokens}
    if layer.is_moe:
        if cand.mode == "expert_parallel":
            # Padding is not dispatched; this GPU runs the experts it owns for
            # every GPU's tokens: on average its own count times top_k.
            routed = real * layer.top_k * skew
        else:
            routed = tokens * layer.top_k
        out["grouped"] = 2.0 * layer.expert_each * routed
    keys = keys_per_query(layer, cand.attention, width)
    if keys:
        out[_attn_class(layer, cand.attention)] = layer.attn_flops_per_key * keys * tokens
    if layer.kda_flops_per_token:
        out["kda"] = layer.kda_flops_per_token * tokens
    return out


def _seconds(flops: dict[str, float], hw: Hardware, cal: Calibration) -> float:
    return sum(f / (hw.peak_flops * cal.eta[c]) for c, f in flops.items())


def vram(model: ModelProfile, hw: Hardware, wl: Workload, cand: Candidate,
         cal: Calibration) -> dict[str, float]:
    """GPU 0's memory (it also holds the FP32 embedding/head masters)."""
    n = hw.n_gpus
    p = model.bytes_per_param
    head = model.head_params or model.embed_params
    per_worker_chunks = max(1, wl.tokens_per_step // (n * wl.chunk_tokens))
    out = {"context": cal.ctx_bytes}
    out["io_replica"] = model.io_params * p
    if cand.train_io:
        out["head_grad_fp32"] = head * 4
        out["io_masters_fp32"] = model.io_params * 4
    stream = model.hidden * model.streams * p
    # Hidden states of every chunk on this worker, plus their upstream grads.
    out["chunk_states"] = 2 * per_worker_chunks * wl.chunk_tokens * stream
    act = 0.0
    for lp in model.layers:
        a = wl.chunk_tokens * lp.act_bytes_per_token * cal.act_multiplier
        if cand.attention == "eager" and lp.attn_heads:
            rows = wl.chunk_tokens / wl.row_width
            a += rows * lp.attn_heads * wl.row_width ** 2 * cal.score_bytes
        act = max(act, a)
    out["activations"] = act
    layer_bytes = [(lp.non_expert_params + lp.expert_params) * p for lp in model.layers]
    in_flight = 2 if cand.overlap else 1
    if cand.mode == "dp":
        out["slots"] = 2 * max(layer_bytes)
        out["grads_in_flight"] = in_flight * max(layer_bytes) * cal.grad_buffer_factor
    else:
        owned = [lp.expert_params * p / n for lp in model.layers]
        out["resident_non_expert"] = sum(lp.non_expert_params * p for lp in model.layers)
        out["slots"] = 2 * max(owned)
        out["grads_in_flight"] = in_flight * max(
            o + lp.non_expert_params * p for o, lp in zip(owned, model.layers, strict=True))
        top_k = max((lp.top_k for lp in model.layers), default=0)
        out["a2a_buffers"] = 2 * wl.chunk_tokens * top_k * model.hidden * p
        if cand.saved_inputs == "vram":
            out["saved_inputs"] = _saved_input_bytes(model, hw, wl)
        out["resident_experts"] = cand.resident_fraction * sum(owned)
    return out


def _message_bytes(model: ModelProfile, hw: Hardware, wl: Workload, layer: LayerProfile) -> float:
    """Bytes one GPU sends in one dispatch (or combine) of one MoE layer."""
    real_per_gpu = wl.real_tokens / hw.n_gpus
    return real_per_gpu * distinct_remote_gpus(hw.n_gpus, layer.top_k) * model.hidden * model.bytes_per_param


def _saved_input_bytes(model: ModelProfile, hw: Hardware, wl: Workload) -> float:
    return sum(_message_bytes(model, hw, wl, lp) for lp in model.layers if lp.is_moe)


def ram(model: ModelProfile, hw: Hardware, wl: Workload, cand: Candidate,
        cal: Calibration) -> dict[str, float]:
    p = model.bytes_per_param
    out = {"overhead": cal.host_overhead_bytes}
    decoder = model.decoder_params * p
    if cand.mode == "expert_parallel":
        resident = cand.resident_fraction * model.expert_params * p
        out["masters"] = decoder - resident
    else:
        out["masters"] = decoder
    if not cand.train_io:
        out["io_masters"] = model.io_params * p
    if cand.capture == "host":
        out["anchors"] = wl.tokens_per_step * len(model.layers) * model.hidden * model.streams * p
    if cand.mode == "expert_parallel" and cand.saved_inputs == "host":
        out["saved_inputs"] = hw.n_gpus * _saved_input_bytes(model, hw, wl)
    return out


def max_resident_fraction(model: ModelProfile, hw: Hardware, wl: Workload, cand: Candidate,
                          cal: Calibration) -> float:
    """Largest share of each GPU's owned experts that still fits in VRAM."""
    base = replace(cand, mode="expert_parallel", resident_fraction=0.0)
    used = sum(vram(model, hw, wl, base, cal).values())
    room = hw.vram_bytes * (1 - cal.vram_margin) - used
    owned = model.expert_params * model.bytes_per_param / hw.n_gpus
    return max(0.0, min(1.0, room / owned)) if owned else 0.0


# ===================================================================== timing
def predict(model: ModelProfile, hw: Hardware, wl: Workload, cand: Candidate,
            cal: Calibration | None = None) -> Prediction:
    cal = cal or Calibration()
    n = hw.n_gpus
    p = model.bytes_per_param
    tokens = wl.tokens_per_step / n
    real = wl.real_tokens / n
    supervised = wl.supervised_tokens / n
    b_in = hw.h2d_bps * cal.transfer_efficiency
    b_out = hw.d2h_bps * cal.transfer_efficiency
    b_p2p = (hw.p2p_bps or min(hw.h2d_bps, hw.d2h_bps) / 2) * cal.transfer_efficiency
    xb = cal.fp8_bytes if cand.exchange == "fp8" else p
    ep = cand.mode == "expert_parallel"
    anchor = tokens * model.hidden * model.streams * p if cand.capture == "host" else 0.0

    phases = {"forward": 0.0, "head": 0.0, "replay": 0.0, "io_update": 0.0}
    busy = dict.fromkeys(RESOURCES, 0.0)
    bound = dict.fromkeys(RESOURCES, 0.0)
    traffic = {"h2d": 0.0, "d2h": 0.0, "grad_exchange_out": 0.0, "a2a_out": 0.0}
    lower = dict.fromkeys(("compute", "h2d", "d2h", "p2p"), 0.0)

    def account(pass_flops: dict[str, float], c_other: float, c_expert: float, a2a_s: float,
                h2d: float, d2h: float, p2p: float, update_s: float) -> float:
        if not ep or not a2a_s:
            compute = c_other + c_expert
        elif cand.a2a == "pipelined":
            compute = c_other + max(c_expert, a2a_s) + min(c_expert, a2a_s) / cand.a2a_splits
        else:
            compute = c_other + a2a_s + c_expert
        inbound = h2d / b_in + p2p / b_p2p
        outbound = d2h / b_out + p2p / b_p2p
        if cand.overlap:
            terms = {"compute": compute + update_s, "h2d": inbound, "d2h": outbound}
            t = max(terms.values())
        else:  # exchange and update follow the replay
            terms = {"compute": compute, "h2d": h2d / b_in}
            t = max(terms.values()) + p2p / b_p2p + d2h / b_out + update_s
        winner = max(terms, key=terms.get)
        if winner == "compute" and ep and a2a_s and cand.a2a == "serial" and a2a_s > c_expert:
            winner = "a2a"
        bound[winner] += t
        busy["compute"] += c_other + c_expert
        busy["a2a"] += a2a_s
        busy["h2d"] += h2d / b_in
        busy["d2h"] += d2h / b_out
        busy["p2p"] += p2p / b_p2p
        traffic["h2d"] += h2d
        traffic["d2h"] += d2h
        traffic["grad_exchange_out"] += p2p
        traffic["a2a_out"] += a2a_s * b_p2p
        lower["compute"] += sum(pass_flops.values()) / hw.peak_flops
        lower["h2d"] += h2d / hw.h2d_bps
        lower["d2h"] += d2h / hw.d2h_bps
        lower["p2p"] += (p2p + a2a_s * b_p2p) / (hw.p2p_bps or b_p2p)
        return t + cal.layer_overhead_s

    for lp in model.layers:
        layer_b = (lp.non_expert_params + lp.expert_params) * p
        flops = forward_flops(lp, cand, tokens, real, wl.row_width, n, cal.expert_skew)
        c_expert = flops.get("grouped", 0.0) / (hw.peak_flops * cal.eta["grouped"])
        c_other = _seconds({k: v for k, v in flops.items() if k != "grouped"}, hw, cal)
        msg = _message_bytes(model, hw, wl, lp) if (ep and lp.is_moe) else 0.0
        a2a_one = msg / b_p2p
        replay_flops = {k: 3 * v for k, v in flops.items()}
        if ep:
            owned = lp.expert_params * p / n * (1 - cand.resident_fraction)
            nonexp = lp.non_expert_params * p
            saved_host = cand.saved_inputs == "host" and lp.is_moe
            fwd_h2d, fwd_d2h = owned, anchor + (msg if saved_host else 0.0)
            replay_msgs = 2 if cand.saved_inputs != "off" else 4
            grad_x = (n - 1) / n * lp.non_expert_params * xb
            rep_h2d = owned + anchor + nonexp + (msg if saved_host else 0.0)
            rep_d2h = owned + nonexp / n
            update_s = (owned + nonexp / n + cand.resident_fraction * lp.expert_params * p / n) \
                / GB * cal.update_s_per_gb
            phases["forward"] += account(flops, c_other, c_expert, 2 * a2a_one,
                                         fwd_h2d, fwd_d2h, 0.0, 0.0)
            phases["replay"] += account(replay_flops, 3 * c_other, 3 * c_expert,
                                        replay_msgs * a2a_one, rep_h2d, rep_d2h, grad_x, update_s)
        else:
            grad_x = (n - 1) / n * (lp.non_expert_params + lp.expert_params) * xb
            update_s = layer_b / n / GB * cal.update_s_per_gb
            phases["forward"] += account(flops, c_other, c_expert, 0.0, layer_b, anchor, 0.0, 0.0)
            phases["replay"] += account(replay_flops, 3 * c_other, 3 * c_expert, 0.0,
                                        layer_b + anchor, layer_b / n, grad_x, update_s)

    head = model.head_params or model.embed_params
    head_flops = 3 * 2.0 * head * supervised
    phases["head"] = head_flops / (hw.peak_flops * cal.eta["head"])
    busy["compute"] += phases["head"]
    lower["compute"] += head_flops / hw.peak_flops
    if cand.train_io:
        io_in = (n - 1) * head * 4  # FP32 head gradients summed on GPU 0
        phases["io_update"] = io_in / b_p2p + model.io_params * 4 / GB * cal.update_s_per_gb
        busy["p2p"] += io_in / b_p2p
    step = sum(phases.values())
    useful = wl.supervised_tokens / step
    vram_b = vram(model, hw, wl, cand, cal)
    ram_b = ram(model, hw, wl, cand, cal)
    bound["compute"] += phases["head"] + phases["io_update"]
    bottleneck = RESOURCES[max(bound, key=bound.get)]
    mfu = 6 * model.active_params_per_token * useful / (n * hw.peak_flops)
    ideal = max(lower.values()) + phases["io_update"]
    return Prediction(
        candidate=cand, workload=wl, step_s=step, phases_s=phases, resource_s=busy,
        bound_s=bound, traffic_bytes=traffic, vram_bytes=vram_b, ram_bytes=ram_b,
        fits_vram=sum(vram_b.values()) <= hw.vram_bytes * (1 - cal.vram_margin),
        fits_ram=sum(ram_b.values()) <= hw.ram_bytes * (1 - cal.ram_margin),
        useful_tok_s=useful, mfu=mfu,
        mfu_all_tokens=6 * model.active_params_per_token * wl.real_tokens / step / (n * hw.peak_flops),
        mode_efficiency=min(1.0, ideal / step),
        bottleneck=bottleneck,
        usd_per_m_tokens=hw.usd_per_hour / 3600 * step / wl.supervised_tokens * 1e6
        if hw.usd_per_hour else None)


# ============================================================ derived answers
def tokens_for_peak(model: ModelProfile, hw: Hardware, wl: Workload, cand: Candidate,
                    cal: Calibration | None = None, fraction: float = 0.9,
                    max_chunks_per_worker: int = 512) -> dict[str, Any]:
    """Smallest tokens/step reaching ``fraction`` of this mode's large-batch
    throughput, the largest that fits host RAM, and whether the first fits."""
    cal = cal or Calibration()
    unit = hw.n_gpus * wl.chunk_tokens

    def at(m: int) -> Prediction:
        return predict(model, hw, replace(wl, tokens_per_step=m * unit), cand, cal)

    peak = at(max_chunks_per_worker).useful_tok_s
    need = next((m for m in range(1, max_chunks_per_worker + 1)
                 if at(m).useful_tok_s >= fraction * peak), max_chunks_per_worker)
    fit = max((m for m in range(1, max_chunks_per_worker + 1) if at(m).fits_ram), default=0)
    chosen = at(need)
    return {"tokens_per_step": need * unit, "chunks_per_worker": need,
            "useful_tok_s": chosen.useful_tok_s, "peak_tok_s": peak,
            "ram_gb": sum(chosen.ram_bytes.values()) / GB, "fits_ram": chosen.fits_ram,
            "max_tokens_fitting_ram": fit * unit,
            "best_fitting_tok_s": at(fit).useful_tok_s if fit else 0.0}


#: Mean time between failures assumed when the user sets none (hours).
#: Conservative guesses, not measured: a rented on-demand node, a spot node.
DEFAULT_MTBF_HOURS = {"on_demand": 72.0, "spot": 6.0}


def checkpoint_interval_s(model: ModelProfile, hw: Hardware, mtbf_hours: float) -> float:
    """Young's approximation: interval = sqrt(2 * checkpoint_time * MTBF)."""
    write_s = model.total_params * model.bytes_per_param / hw.disk_bps
    return math.sqrt(2 * write_s * mtbf_hours * 3600)


# =================================================================== presets
#: Spec-sheet machines for planning without a probe. Bandwidths are guesses
#: until probed: PCIe 5.0 x16 links, no NVLink.
PRESETS: dict[str, Hardware] = {
    "5x-rtx-pro-6000": Hardware(
        name="5x RTX PRO 6000 Blackwell (96 GB, PCIe 5.0, no NVLink), ~880 GB RAM",
        n_gpus=5, vram_bytes=97887 * 2**20, ram_bytes=880 * GB, peak_flops=500e12,
        h2d_bps=50 * GB, d2h_bps=50 * GB, p2p_bps=25 * GB, disk_bps=2 * GB,
        usd_per_hour=12.45, h2d_alone_bps=55 * GB),
}
