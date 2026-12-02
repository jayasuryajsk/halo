"""Memory and PCIe transfer planning without loading weights.

Builds the model on the meta device from its config and estimates host RAM,
per-GPU VRAM, PCIe bytes per step, and DMA calls per step — accounting for
visit-count GPU layer pinning, single-DMA flat slots, split non-expert pinning,
and FP8 expert weight streaming.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from .config import RunConfig
from .engine.engine import select_pinned_layers
from .engine.slots import routed_expert_param_names
from .utils import auto_model_class, parse_dtype


def _bytes(tensors) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


def plan(config: RunConfig, n_workers: int) -> dict[str, Any]:
    from transformers import AutoConfig

    from .adapters import adapter_for

    hf_config = AutoConfig.from_pretrained(
        config.model.path, trust_remote_code=config.model.trust_remote_code
    )
    if hasattr(hf_config, "quantization_config"):
        del hf_config.quantization_config
    dtype = parse_dtype(config.model.dtype)
    with torch.device("meta"):
        model = auto_model_class(hf_config).from_config(
            hf_config, dtype=dtype, trust_remote_code=config.model.trust_remote_code
        )
    adapter = adapter_for(model, config.model.adapter)

    n_layers = adapter.num_layers()
    layer_bytes: list[int] = []
    expert_bytes: list[int] = []
    non_expert_bytes: list[int] = []
    expert_numel: list[int] = []
    expert_scale_bytes: list[int] = []
    layer_tensors: list[int] = []
    expert_tensors: list[int] = []
    total_layer_params = 0

    for i in range(n_layers):
        layer_mod = adapter.new_layer(i).to(dtype)
        sd = layer_mod.state_dict()
        exp_names = routed_expert_param_names(layer_mod)
        lb = _bytes(sd.values())
        eb = _bytes(v for k, v in sd.items() if k in exp_names)
        nb = lb - eb
        e_num = sum(v.numel() for k, v in sd.items() if k in exp_names)
        e_scale = sum(
            (v.numel() // max(1, v.shape[-1])) * 4
            for k, v in sd.items()
            if k in exp_names and v.ndim >= 2
        )
        layer_bytes.append(lb)
        expert_bytes.append(eb)
        non_expert_bytes.append(nb)
        expert_numel.append(e_num)
        expert_scale_bytes.append(e_scale)
        layer_tensors.append(len(sd))
        expert_tensors.append(len(exp_names))
        total_layer_params += sum(v.numel() for v in sd.values())

    io = adapter.io_parameters()
    io_bytes = _bytes(p for _, p in io)
    text = adapter.config
    hidden = text.hidden_size
    streams = getattr(text, "hc_mult", None) or 1
    chunk_tokens = config.data.chunk_tokens
    chunks = config.train.chunks_per_step or n_workers
    compute = parse_dtype(config.engine.compute_dtype).itemsize
    schedule = adapter.execution_schedule()
    dummy_ids = torch.empty((1, chunk_tokens), dtype=torch.long, device="meta")
    anchors = adapter.anchor_numel(dummy_ids) * chunks * compute
    masters = sum(layer_bytes)

    visits: dict[int, int] = {}
    for step in schedule:
        visits[step.layer] = visits.get(step.layer, 0) + 1
    loop_grad_dtype = config.engine.loop_grad_dtype or config.engine.compute_dtype
    loop_grad_itemsize = parse_dtype(loop_grad_dtype).itemsize
    per_layer_loop_grad = [
        (layer_bytes[i] // dtype.itemsize * loop_grad_itemsize) if visits.get(i, 0) > 1 else 0
        for i in range(n_layers)
    ]

    head = adapter.head_parameter()
    vocab = head.shape[0]
    pin_non_expert = bool(config.engine.pin_non_expert)
    weight_stream = config.engine.weight_stream
    ep_div = n_workers if config.engine.expert_parallel else 1

    # Slot size: if pin_non_expert, slots only hold routed experts (+ fp8 scratch if fp8)
    slot_layer_bytes = [
        (expert_bytes[i] // ep_div if (pin_non_expert and expert_bytes[i] > 0) else layer_bytes[i])
        for i in range(n_layers)
    ]
    fp8_slot_scratch = (
        max(expert_numel[i] + expert_scale_bytes[i] for i in range(n_layers)) // ep_div
        if weight_stream == "fp8"
        else 0
    )
    gpu_slots = 2 * (max(slot_layer_bytes, default=0) + fp8_slot_scratch)
    gpu_replica = _bytes([adapter.embedding_parameter()]) // dtype.itemsize * compute * (
        1 if adapter.head_parameter() is adapter.embedding_parameter() else 2
    )
    gpu_head_grad = vocab * hidden * 4 if config.train.train_io else 0
    per_worker_tokens = chunk_tokens * math.ceil(chunks / n_workers)
    gpu_activations = per_worker_tokens * hidden * streams * compute * 3 + chunk_tokens * hidden * 40
    base_gpu_bytes = gpu_slots + gpu_replica + gpu_head_grad + gpu_activations

    # Optimization 1: Auto visit-count GPU layer pinning (single-GPU resident layers)
    res_mode = "auto" if config.engine.auto_pin_layers else config.engine.resident_layers
    pinned_indices: list[int] = []
    if n_workers == 1:
        if res_mode == "loop":
            pinned_indices = sorted(i for i, c in visits.items() if c > 1)
        elif res_mode == "auto":
            budget_gib = config.engine.gpu_vram_budget_gib
            if budget_gib is None and torch.cuda.is_available():
                _, total_b = torch.cuda.mem_get_info(0)
                budget_gib = total_b / 2**30
            if budget_gib is not None:
                budget_bytes = int(budget_gib * 2**30)
                # Account for pinned non-expert weights first if pin_non_expert is enabled
                non_exp_reserve = sum(non_expert_bytes) if pin_non_expert else 0
                safety = min(int(1.5 * 2**30), int(0.08 * budget_bytes))
                avail = max(0, budget_bytes - base_gpu_bytes - non_exp_reserve - safety)
                pinned_indices = select_pinned_layers(
                    layer_bytes,
                    visits,
                    available_bytes=avail,
                    loop_grad_bytes=per_layer_loop_grad,
                )
    pinned_set = set(pinned_indices)

    # If every layer is pinned on GPU, slots are unused
    if len(pinned_set) == n_layers:
        gpu_slots = 0

    pinned_weight_bytes = sum(layer_bytes[i] for i in pinned_set)
    pinned_loop_grad_bytes = sum(per_layer_loop_grad[i] for i in pinned_set)
    host_loop_grad_bytes = sum(
        per_layer_loop_grad[i] for i in range(n_layers) if i not in pinned_set
    )
    pinned_non_exp_bytes = (
        sum(non_expert_bytes[i] for i in range(n_layers) if i not in pinned_set)
        if pin_non_expert
        else 0
    )

    # Host RAM: masters (non-resident + copy) + anchors + non-resident loop grads + IO + FP8 shadow
    fp8_shadow_bytes = (
        sum(
            expert_numel[i] + expert_scale_bytes[i]
            for i in range(n_layers)
            if i not in pinned_set and expert_numel[i] > 0
        )
        if weight_stream == "fp8"
        else 0
    )

    # Exact PCIe traffic & DMA call count per optimizer step
    stream_steps = [s.layer for s in schedule if s.layer not in pinned_set]
    h2d_bytes = 0
    h2d_calls = 0

    def _layer_h2d(layer_idx: int) -> tuple[int, int]:
        has_exp = expert_bytes[layer_idx] > 0
        if pin_non_expert and has_exp:
            if weight_stream == "fp8":
                b = (expert_numel[layer_idx] + expert_scale_bytes[layer_idx]) // ep_div
                c = 2 * expert_tensors[layer_idx]
            else:
                b = expert_bytes[layer_idx] // ep_div
                c = 1 if ep_div == 1 else expert_tensors[layer_idx]
            return b, c
        if weight_stream == "fp8" and has_exp:
            b = non_expert_bytes[layer_idx] + (
                expert_numel[layer_idx] + expert_scale_bytes[layer_idx]
            ) // ep_div
            c = (layer_tensors[layer_idx] - expert_tensors[layer_idx]) + 2 * expert_tensors[layer_idx]
            return b, c
        b = non_expert_bytes[layer_idx] + expert_bytes[layer_idx] // ep_div
        c = 1 if ep_div == 1 else layer_tensors[layer_idx]
        return b, c

    # Forward streams all non-resident steps; backward reloads all except the last 2 already in slots.
    for layer_idx in stream_steps:
        b, c = _layer_h2d(layer_idx)
        h2d_bytes += b
        h2d_calls += c
    for layer_idx in stream_steps[:-2]:
        b, c = _layer_h2d(layer_idx)
        h2d_bytes += b
        h2d_calls += c

    # D2H writeback happens once per unique non-resident physical layer;
    # in fp8 mode, the final optimizer visit also reloads the intact BF16/FP32 master once
    # so fused GPU Adafactor + GPU FP8 re-quantization run at full device speed.
    d2h_bytes = 0
    d2h_calls = 0
    for i in range(n_layers):
        if i in pinned_set:
            continue
        has_exp = expert_bytes[i] > 0
        if weight_stream == "fp8" and has_exp:
            h2d_bytes += expert_bytes[i] // ep_div
            h2d_calls += expert_tensors[i]
        if pin_non_expert and has_exp:
            d2h_bytes += expert_bytes[i] // ep_div
            d2h_calls += 1 if (ep_div == 1 and weight_stream == "bf16") else expert_tensors[i]
        else:
            d2h_bytes += non_expert_bytes[i] + expert_bytes[i] // ep_div
            d2h_calls += 1 if (ep_div == 1 and weight_stream == "bf16") else layer_tensors[i]

    gpu_total = (
        gpu_slots
        + gpu_replica
        + gpu_head_grad
        + gpu_activations
        + pinned_weight_bytes
        + pinned_loop_grad_bytes
        + pinned_non_exp_bytes
    )
    io_fp32 = io_bytes / dtype.itemsize * 4 if config.train.train_io else 0.0
    host_total = masters + anchors + host_loop_grad_bytes + io_fp32 + fp8_shadow_bytes

    gib = 2**30
    return {
        "layers": n_layers,
        "logical_steps": len(schedule),
        "parameters_b": round((total_layer_params + sum(p.numel() for _, p in io)) / 1e9, 3),
        "host": {
            "masters_gib": round(masters / gib, 1),
            "anchors_gib": round(anchors / gib, 1),
            "loop_grads_gib": round(host_loop_grad_bytes / gib, 1),
            "fp8_shadow_gib": round(fp8_shadow_bytes / gib, 1),
            "io_fp32_gib": round(io_fp32 / gib, 1),
            "total_gib": round(host_total / gib, 1),
        },
        "gpu_per_worker": {
            "slots_gib": round(gpu_slots / gib, 1),
            "resident_layers_gib": round((pinned_weight_bytes + pinned_loop_grad_bytes) / gib, 1),
            "pinned_non_expert_gib": round(pinned_non_exp_bytes / gib, 1),
            "embedding_and_head_gib": round(gpu_replica / gib, 1),
            "head_grad_fp32_gib": round(gpu_head_grad / gib, 1),
            "activations_rough_gib": round(gpu_activations / gib, 1),
            "total_rough_gib": round(gpu_total / gib, 1),
        },
        "transfer": {
            "h2d_gib_per_step": round(h2d_bytes / gib, 2),
            "d2h_gib_per_step": round(d2h_bytes / gib, 2),
            "pcie_gib_per_step": round((h2d_bytes + d2h_bytes) / gib, 2),
            "dma_calls_per_step": int(h2d_calls + d2h_calls),
            "resident_layers": len(pinned_indices),
            "resident_layer_indices": pinned_indices,
            "pin_non_expert": pin_non_expert,
            "weight_stream": weight_stream,
        },
        "notes": "GPU activations are a heuristic; run one step to measure. "
                 "Lower data.chunk_tokens if GPU memory is tight.",
    }
