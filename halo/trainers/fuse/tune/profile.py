"""What the cost model needs to know about a model, read off its meta-device build.

No weights are loaded: the model is built on the meta device from its config,
and every decoder layer is split into routed-expert parameters (stacks that
belong to one of ``n_experts`` experts) and everything else. FLOPs are the
usual 2 per multiply-accumulate; the attention score term, which grows with
the number of keys each query sees, is kept separate.
"""

from __future__ import annotations

from typing import Any

import torch

from .cost import LayerProfile, ModelProfile


def _first(config: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return value
    return default


def _attention(config: Any, index: int) -> tuple[str, float, int | None]:
    """(class, FLOPs per query per key, key cap) for layer ``index``."""
    layer_types = getattr(config, "layer_types", None)
    kind = layer_types[index] if layer_types else "full_attention"
    heads = config.num_attention_heads
    if kind == "linear_attention":
        return "kda", 0.0, None
    if kind in ("indexed_attention", "deepseek_sparse_attention"):
        qk = _first(config, "qk_head_dim") or (config.qk_nope_head_dim + config.qk_rope_head_dim)
        per_key = 2.0 * heads * (qk + config.v_head_dim)
        # The indexer scores pooled keys with its own small heads.
        pool = _first(config, "index_kpool", default=1) or 1
        per_key += 2.0 * config.index_n_heads * config.index_head_dim / pool
        return "dsa", per_key, _first(config, "index_topk")
    head_dim = _first(config, "head_dim") or config.hidden_size // heads
    return "attention", 4.0 * heads * head_dim, getattr(config, "sliding_window", None) \
        if kind == "sliding_attention" else None


def profile_model(model: torch.nn.Module, name: str = "") -> ModelProfile:
    from ..adapters import adapter_for

    adapter = adapter_for(model)
    config = adapter.config
    n_experts = int(_first(config, "n_routed_experts", "num_experts", "num_local_experts", default=0))
    top_k = int(_first(config, "num_experts_per_tok", "num_experts_per_token", default=0))
    hidden = config.hidden_size
    streams = int(_first(config, "hc_mult", default=1))
    layers = []
    for index in range(adapter.num_layers()):
        routed = other = 0
        for pname, parameter in adapter.layers[index].named_parameters():
            if n_experts and "experts" in pname and "shared" not in pname:
                routed += parameter.numel()
            else:
                other += parameter.numel()
        attn_class, per_key, key_cap = _attention(config, index)
        kda = 0.0
        if attn_class == "kda":
            # Chunked delta-rule recurrence (chunk 64): state update plus intra-chunk scores.
            linear = getattr(config, "linear_attn_config", None) or {}
            h = _first(config, "linear_num_heads") or linear.get("num_heads", config.num_attention_heads)
            d = _first(config, "linear_head_dim") or linear.get("head_dim", hidden // config.num_attention_heads)
            kda = 4.0 * h * d * (d + 64)
        if routed:
            inter = top_k * config.moe_intermediate_size + \
                int(_first(config, "n_shared_experts", default=0)) * config.moe_intermediate_size
        else:
            inter = config.intermediate_size
        # Activations a layer's forward+backward keeps per token (BF16): the
        # residual streams in and out, attention projections and the MLP
        # intermediates. A rough count; calibration scales it.
        act = 2 * (4 * hidden * streams + 6 * hidden + 3 * inter)
        layers.append(LayerProfile(
            kind=f"{attn_class}/{'sparse' if routed else 'dense'}",
            non_expert_params=other,
            expert_params=routed,
            n_experts=n_experts if routed else 0,
            top_k=top_k if routed else 0,
            attn_class=attn_class,
            attn_flops_per_key=per_key,
            attn_key_cap=key_cap,
            act_bytes_per_token=act,
            attn_heads=config.num_attention_heads if attn_class != "kda" else 0,
            kda_flops_per_token=kda,
        ))
    embed = adapter.embedding_parameter()
    head = adapter.head_parameter()
    return ModelProfile(
        name=name or getattr(config, "_name_or_path", "") or type(model).__name__,
        layers=tuple(layers), hidden=hidden, streams=streams, vocab=int(head.shape[0]),
        embed_params=embed.numel(),
        head_params=0 if head is embed else head.numel(),
    )


def profile_config(path: str, trust_remote_code: bool = False) -> ModelProfile:
    """Profile a model from its config alone (a local dir or a Hugging Face id)."""
    from transformers import AutoConfig

    from ..utils import auto_model_class

    config = AutoConfig.from_pretrained(path, trust_remote_code=trust_remote_code)
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    with torch.device("meta"):
        model = auto_model_class(config).from_config(config, dtype=torch.bfloat16,
                                                     trust_remote_code=trust_remote_code)
    return profile_model(model, name=str(path))
