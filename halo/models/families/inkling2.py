"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.env import env_flag
from halo.kernels.inkling2_moe import inkling2_grouped_moe_forward
from halo.kernels.inkling2_ops import (
    inkling2_add_cast,
    inkling2_dual_rmsnorm_cat,
    inkling2_dynamic_short_conv,
    inkling2_l2_clip,
    inkling2_message_gate_mix,
    inkling2_rmsnorm_cast,
    inkling2_short_conv,
    inkling2_sigmoid_gate_mul,
    inkling2_unweighted_rmsnorm,
)
from halo.kernels.inkling2_residuals import inkling2_block_attention_residual
from halo.kernels.inkling2_swiglu import inkling2_softcapped_swiglu
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start,
# whether a row restarts, and cached log-scaling factors.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
_LOG_SCALE_TAU_ATTR = "_inkling2_log_scale_tau"
# Deferred ``message_input`` handoff so gradient checkpointing recomputes messages inside each looped layer instead of
# holding all 24 fp32 ``[B, S, 4, H]`` message tensors live across the forward pass.
_DEFER_MSG_ATTR = "_inkling2_defer_messages"
_DEFERRED_MSG_ATTR = "_inkling2_deferred_message_spec"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states. On CUDA runs the fused Triton residual kernel with zero
    ``[B, S, M, H]`` fp32 allocation; on CPU keeps the two-matmul fallback."""
    if block_states.is_cuda and env_flag("HALO_INKLING2_TRITON_RESIDUAL", default=True):
        hidden_size = partial_block_states.shape[-1]
        queries = self.query.view(-1, hidden_size)
        return inkling2_block_attention_residual(
            block_states, partial_block_states, queries, eps=self.norm.eps
        ).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. On CUDA fuses the dual unweighted RMSNorm +
    concat + cast and the final tanh gate mix into Triton kernels while keeping the three linear calls intact for
    FSDP2 and PEFT hooks."""
    if hidden_states.is_cuda and env_flag("HALO_INKLING2_TRITON_OPS", default=True):
        gate_in = inkling2_dual_rmsnorm_cat(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype)
        gate_hidden_states = self.down_proj(gate_in).float()
        forget_raw = _gate_projection(self.forget_gate_proj, gate_hidden_states)
        message_raw = _gate_projection(self.message_gate_proj, gate_hidden_states)
        return inkling2_message_gate_mix(hidden_states, message, forget_raw, message_raw)
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states. When deferred under gradient checkpointing, hands a zero-byte handle to the loop layer so
    messages are computed inside the layer's checkpoint boundary instead of staying live across all 24 loop calls."""
    if getattr(self, _DEFER_MSG_ATTR, False):
        token = block_states.new_empty(0)
        setattr(token, _DEFERRED_MSG_ATTR, (self, block_states, partial_block_states, loop_layer_idx))
        return token
    if block_states.is_cuda and env_flag("HALO_INKLING2_TRITON_RESIDUAL", default=True):
        return inkling2_block_attention_residual(
            block_states, partial_block_states, self.query[loop_layer_idx], eps=self.norm.eps
        )
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _cached_log_scale_tau(position_ids: torch.Tensor, alpha: float, n_floor: float) -> torch.Tensor:
    cache = getattr(position_ids, _LOG_SCALE_TAU_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _LOG_SCALE_TAU_ATTR, cache)
    key = (alpha, n_floor)
    if key not in cache:
        cache[key] = 1.0 + alpha * torch.log(((position_ids + 1).float() / n_floor).clamp(min=1.0))
    return cache[key]


def _unweighted_rmsnorm_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and env_flag("HALO_INKLING2_TRITON_OPS", default=True):
            return inkling2_unweighted_rmsnorm(hidden_states, self.eps)
        return upstream(self, hidden_states)

    return forward


class _FusedLoRALinearFn(torch.autograd.Function):
    """Single-adapter no-dropout LoRA linear using in-place ``addmm_`` epilogues in both forward and backward,
    eliminating the ``[T, Out]`` LoRA temporary buffer, elementwise scaling kernel, and residual add kernel."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, w_base: torch.Tensor, w_a: torch.Tensor, w_b: torch.Tensor, scaling: float
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        if x2.stride(1) != 1:
            x2 = x2.contiguous()
        h = torch.mm(x2, w_a.t())
        out = torch.mm(x2, w_base.t())
        out.addmm_(h, w_b.t(), alpha=scaling)
        ctx.save_for_backward(x2, w_base, w_a, w_b, h)
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2, w_base, w_a, w_b, h = ctx.saved_tensors
        do2 = grad_out.reshape(-1, w_base.shape[0])
        if do2.stride(1) != 1:
            do2 = do2.contiguous()
        dx = torch.mm(do2, w_base)
        dh = torch.mm(do2, w_b)
        dx.addmm_(dh, w_a, alpha=ctx.scaling)
        d_a = torch.mm((dh * ctx.scaling).t(), x2) if ctx.needs_input_grad[2] else None
        d_b = torch.mm(do2.t(), h * ctx.scaling) if ctx.needs_input_grad[3] else None
        return dx.view(ctx.orig_shape), None, d_a, d_b, None


def _fast_linear(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Fast path for single-adapter no-dropout PEFT ``lora.Linear`` on frozen bf16/fp16 base weights."""
    active = getattr(mod, "active_adapters", None)
    if (
        active is not None
        and x.is_cuda
        and len(active) == 1
        and not getattr(mod, "merged", True)
        and not getattr(mod, "disable_adapters", True)
        and env_flag("HALO_INKLING2_TRITON_OPS", default=True)
    ):
        adapter = active[0]
        base = getattr(mod, "base_layer", None)
        lora_a_map = getattr(mod, "lora_A", None)
        lora_b_map = getattr(mod, "lora_B", None)
        dropout_map = getattr(mod, "lora_dropout", None)
        scaling_map = getattr(mod, "scaling", None)
        use_dora = getattr(mod, "use_dora", {})
        if (
            type(base) is nn.Linear
            and base.bias is None
            and not base.weight.requires_grad
            and not hasattr(base.weight, "_local_tensor")
            and lora_a_map is not None
            and lora_b_map is not None
            and adapter in lora_a_map
            and adapter in lora_b_map
            and not use_dora.get(adapter, False)
            and getattr(mod, "lora_magnitude_vector", None) is None
            and isinstance(dropout_map[adapter], nn.Identity)
        ):
            la = lora_a_map[adapter]
            lb = lora_b_map[adapter]
            if (
                type(la) is nn.Linear
                and type(lb) is nn.Linear
                and la.bias is None
                and lb.bias is None
                and not hasattr(la.weight, "_local_tensor")
                and not hasattr(lb.weight, "_local_tensor")
                and x.dtype == base.weight.dtype == la.weight.dtype == lb.weight.dtype
            ):
                return _FusedLoRALinearFn.apply(x, base.weight, la.weight, lb.weight, float(scaling_map[adapter]))
    return mod(x)


def _query_projection_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and env_flag("HALO_INKLING2_TRITON_OPS", default=True):
            states = _fast_linear(self.linear, hidden_states)
            states = states.view(*states.shape[:-1], -1, self.head_dim)
            return self.norm(states, position_ids).transpose(1, 2)
        return upstream(self, hidden_states, position_ids)

    return forward


def _kv_projection_forward(upstream):
    @takes_legacy_cache_names
    def forward(self, hidden_states: torch.Tensor, cache=None, conv_mask=None, cache_offset: int = 0, **kwargs):
        if hidden_states.is_cuda and cache is None and env_flag("HALO_INKLING2_TRITON_OPS", default=True):
            states = _fast_linear(self.linear, hidden_states)
            states = self.sconv(
                states, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
            )
            states = states.view(*states.shape[:-1], -1, self.head_dim)
            return self.norm(states).transpose(1, 2)
        return upstream(self, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)

    return forward


def _gated_output_projection_forward(upstream):
    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if attn_output.is_cuda and env_flag("HALO_INKLING2_TRITON_OPS", default=True):
            gate_logits = self.gate_proj(hidden_states)
            return _fast_linear(self.linear, inkling2_sigmoid_gate_mul(attn_output, gate_logits))
        return upstream(self, attn_output, hidden_states)

    return forward


def _l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and hidden_states.ndim >= 2 and env_flag("HALO_INKLING2_TRITON_OPS", default=True):
            return inkling2_l2_clip(hidden_states, self.threshold)
        return upstream(self, hidden_states)

    return forward


def _scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if hidden_states.is_cuda and hidden_states.ndim >= 2 and env_flag("HALO_INKLING2_TRITON_OPS", default=True):
            return inkling2_l2_clip(hidden_states, self.threshold, scale=self.scale)
        return upstream(self, hidden_states, position_ids)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and hidden_states.ndim >= 2 and env_flag("HALO_INKLING2_TRITON_OPS", default=True):
            tau = _cached_log_scale_tau(
                position_ids, self.log_scale.log_scaling_alpha, self.log_scale.log_scaling_n_floor
            )
            return inkling2_l2_clip(hidden_states, self.l2_clip.threshold, scale=self.scale, tau=tau)
        return upstream(self, hidden_states, position_ids)

    return forward


def _experts_forward(upstream):
    """Fused Triton gather + grouped_mm + fused weighted combine on single-GPU CUDA bf16/fp16."""

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and not getattr(self, "_is_expert_parallel", False)
            and not getattr(self, "has_bias", False)
            and not getattr(self, "has_post_expert_norm", False)
            and not getattr(self, "is_transposed", False)
            and getattr(self, "has_gate", True)
            and getattr(self.config, "_experts_implementation", "grouped_mm") in (None, "grouped_mm")
            and env_flag("HALO_INKLING2_TRITON_MOE", default=True)
        ):
            return inkling2_grouped_moe_forward(
                hidden_states,
                top_k_index,
                top_k_weights,
                self.gate_up_proj,
                self.down_proj,
                self._apply_gate,
                self.num_experts,
            )
        return upstream(self, hidden_states, top_k_index, top_k_weights)

    return forward


def _softcapped_swiglu_forward(upstream):
    """Fused Triton SoftcappedSwiGLU on CUDA bf16/fp16; upstream eager path on CPU or fp32."""

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if (
            gate.is_cuda
            and gate.dtype in (torch.bfloat16, torch.float16)
            and env_flag("HALO_INKLING2_TRITON_SWIGLU", default=True)
        ):
            return inkling2_softcapped_swiglu(gate, up, self.gate_softcap.softcap, self.up_softcap.softcap)
        return upstream(self, gate, up)

    return forward


def _fused_head_causal_lm_forward(upstream, output_cls, *, multimodal: bool):
    """Chunked fused linear + softcap cross-entropy on CUDA training forwards with labels, avoiding the
    ``[B, S, V]`` fp32 logits allocation while matching ``logit_softcap(lm_head(h).float())``."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids=None,
        *args,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        has_labels = labels is not None or shift_labels is not None
        can_fuse = (
            self.training
            and has_labels
            and not args
            and isinstance(logits_to_keep, int)
            and logits_to_keep == 0
            and type(self.lm_head) is nn.Linear
            and self.lm_head.bias is None
            and self.lm_head.weight.is_cuda
            and self.lm_head.weight.dtype in (torch.bfloat16, torch.float16)
            and env_flag("HALO_INKLING2_FUSED_HEAD_LOSS", default=True)
        )
        if not can_fuse:
            return upstream(
                self,
                input_ids,
                *args,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        shift_labels = kwargs.pop("shift_labels", None)
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        return_token_accuracy = bool(kwargs.pop("return_token_accuracy", False))
        return_dict = kwargs.get("return_dict")
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        if shift_labels is None:
            shift_hidden = hidden_states[..., :-1, :].contiguous().reshape(-1, hidden_states.shape[-1])
            shift_targets = labels[..., 1:].contiguous().reshape(-1)
        else:
            shift_hidden = hidden_states.contiguous().reshape(-1, hidden_states.shape[-1])
            shift_targets = shift_labels.contiguous().reshape(-1)

        weight = self.lm_head.weight
        if not weight.requires_grad:
            weight = weight.detach()

        reduction = "sum" if num_items_in_batch is not None else "mean"
        ce = liger_fused_linear_cross_entropy(
            shift_hidden,
            weight,
            shift_targets,
            None,
            ignore_index=-100,
            softcap=self.logit_softcap.softcap,
            reduction=reduction,
            accum_dtype=torch.float32,
            return_predicted_tokens=return_token_accuracy,
        )
        if return_token_accuracy:
            loss = ce.loss
            valid = shift_targets != -100
            token_accuracy = ((ce.predicted_tokens == shift_targets) & valid).sum() / valid.sum().clamp(min=1)
        else:
            loss = ce.loss if hasattr(ce, "loss") else ce
            token_accuracy = None

        if num_items_in_batch is not None:
            loss = loss / num_items_in_batch

        out_kwargs = {
            "loss": loss,
            "logits": None,
            "cache": outputs.cache,
            "hidden_states": outputs.hidden_states,
            "attentions": outputs.attentions,
            "router_logits": getattr(outputs, "router_logits", None),
        }
        if multimodal:
            out_kwargs["image_outputs"] = getattr(outputs, "image_outputs", None)
            out_kwargs["video_outputs"] = getattr(outputs, "video_outputs", None)
        result = output_cls(**out_kwargs)
        if token_accuracy is not None:
            result.token_accuracy = token_accuracy
        if return_dict is False:
            return result.to_tuple()
        return result

    return forward


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = _fast_linear(self.linear, hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _norm_to_dtype(norm_mod: nn.Module, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Fused RMSNorm writing directly in ``dtype`` when ``x`` is fp32 CUDA, avoiding the fp32->bf16 cast copy."""
    weight = getattr(norm_mod, "weight", None)
    eps = getattr(norm_mod, "variance_epsilon", None)
    if (
        x.is_cuda
        and x.dtype == torch.float32
        and weight is not None
        and eps is not None
        and weight.dtype == dtype
        and not hasattr(weight, "_local_tensor")
    ):
        return inkling2_rmsnorm_cast(x, weight, eps, dtype)
    return norm_mod(x).to(dtype)


def _decoder_layer_fast_body(
    self,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    messages: torch.Tensor | None,
    kwargs: dict,
) -> torch.Tensor:
    """Unified CUDA fast body for all four Inkling 2 / Inkling-2-Mini decoder layer classes: fuses
    ``RMSNorm(...).to(dtype)`` and both residual cast-adds so no intermediate fp32 copies are allocated."""
    dtype = hidden_states.dtype
    block_residual = hidden_states
    is_loop = hasattr(self, "q_message_gate")
    has_qkv_norms = hasattr(self, "q_input_layernorm")

    attn_mask = kwargs.get("attention_mask")
    rel_dist = kwargs.get("relative_distance")
    conv_mask = kwargs.get("conv_mask")
    extra_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k not in ("attention_mask", "relative_distance", "conv_mask", "cache", "messages")
    }

    if has_qkv_norms:
        if self.attention_input is None:
            qh = kh = vh = hidden_states
        else:
            qh, kh, vh = self.attention_input(block_states, hidden_states)
        if is_loop and messages is not None:
            qm, km, vm, mlpm = messages.unbind(-2)
            qh = self.q_message_gate(qh, qm)
            kh = self.k_message_gate(kh, km)
            vh = self.v_message_gate(vh, vm)
        q_in = _norm_to_dtype(self.q_input_layernorm, qh, dtype)
        k_in = _norm_to_dtype(self.k_input_layernorm, kh, dtype)
        v_in = _norm_to_dtype(self.v_input_layernorm, vh, dtype)
        hidden_states, _ = self.self_attn(
            hidden_states=q_in,
            key_hidden_states=k_in,
            value_hidden_states=v_in,
            attention_mask=attn_mask,
            relative_distance=rel_dist,
            conv_mask=conv_mask,
            cache=None,
            **extra_kwargs,
        )
    else:
        if self.attention_input is not None:
            hidden_states = self.attention_input(block_states, hidden_states)[0]
        if is_loop:
            if messages is None:
                q_in = k_in = v_in = _norm_to_dtype(self.input_layernorm, hidden_states, dtype)
            else:
                qm, km, vm, mlpm = messages.unbind(-2)
                q_in = _norm_to_dtype(self.input_layernorm, self.q_message_gate(hidden_states, qm), dtype)
                k_in = _norm_to_dtype(self.input_layernorm, self.k_message_gate(hidden_states, km), dtype)
                v_in = _norm_to_dtype(self.input_layernorm, self.v_message_gate(hidden_states, vm), dtype)
            hidden_states, _ = self.self_attn(
                hidden_states=q_in,
                key_hidden_states=k_in,
                value_hidden_states=v_in,
                attention_mask=attn_mask,
                relative_distance=rel_dist,
                conv_mask=conv_mask,
                cache=None,
                **extra_kwargs,
            )
        else:
            q_in = _norm_to_dtype(self.input_layernorm, hidden_states, dtype)
            hidden_states, _ = self.self_attn(
                hidden_states=q_in,
                attention_mask=attn_mask,
                relative_distance=rel_dist,
                conv_mask=conv_mask,
                cache=None,
                **extra_kwargs,
            )

    hidden_states = self.post_attention_convolution(hidden_states, cache=None, conv_mask=conv_mask, **extra_kwargs)

    if self.is_block_boundary:
        residual = hidden_states = hidden_states.float()
        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
    else:
        residual = hidden_states = inkling2_add_cast(block_residual, hidden_states, torch.float32)

    hidden_states = self.mlp_input(block_states, hidden_states)[0]
    if is_loop and messages is not None:
        hidden_states = self.mlp_message_gate(hidden_states, mlpm)
    hidden_states = self.mlp(_norm_to_dtype(self.post_attention_layernorm, hidden_states, dtype))
    hidden_states = self.post_mlp_convolution(hidden_states, cache=None, conv_mask=conv_mask, **extra_kwargs)
    return inkling2_add_cast(residual, hidden_states, dtype)


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Also materializes
    deferred looped-layer messages inside the checkpoint boundary when checkpointed."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        msg_mod = kwargs.pop("_deferred_msg_mod", None)
        if msg_mod is not None:
            loop_idx = kwargs.pop("_deferred_loop_idx")
            hidden_states, block_states, prev_blocks, prev_hidden = args[:4]
            prev_defer = getattr(msg_mod, _DEFER_MSG_ATTR, False)
            setattr(msg_mod, _DEFER_MSG_ATTR, False)
            try:
                messages = msg_mod(prev_blocks, prev_hidden, loop_idx)
            finally:
                setattr(msg_mod, _DEFER_MSG_ATTR, prev_defer)
            args = (hidden_states, block_states, messages, *args[4:])

        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            if (
                len(args) >= 2
                and isinstance(args[0], torch.Tensor)
                and args[0].is_cuda
                and args[0].dtype in (torch.bfloat16, torch.float16)
                and kwargs.get("cache") is None
                and env_flag("HALO_INKLING2_TRITON_OPS", default=True)
            ):
                messages = args[2] if len(args) >= 3 else kwargs.get("messages")
                return _decoder_layer_fast_body(self, args[0], args[1], messages, kwargs)
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def _loop_text_model_forward(upstream):
    """Defers ``message_input`` into each looped layer's checkpoint boundary during gradient-checkpointed training."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        defer = (
            self.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and kwargs.get("cache") is None
            and kwargs.get("past_key_values") is None
            and env_flag("HALO_INKLING2_CHECKPOINT_MESSAGES", default=True)
        )
        if not defer:
            return upstream(self, *args, **kwargs)
        setattr(self.message_input, _DEFER_MSG_ATTR, True)
        try:
            return upstream(self, *args, **kwargs)
        finally:
            setattr(self.message_input, _DEFER_MSG_ATTR, False)

    return forward


def _loop_layer_call(upstream_call):
    """Unpacks a deferred message handle into positional tensor args before ``GradientCheckpointingLayer.__call__``
    so both reentrant and non-reentrant checkpoints track gradients through ``previous_block_states`` and
    ``previous_hidden_states``."""

    @functools.wraps(upstream_call)
    def __call__(self, *args, **kwargs):
        if len(args) >= 3 and getattr(args[2], _DEFERRED_MSG_ATTR, None) is not None:
            msg_mod, prev_blocks, prev_hidden, loop_idx = getattr(args[2], _DEFERRED_MSG_ATTR)
            args = (args[0], args[1], prev_blocks, prev_hidden, *args[3:])
            kwargs = {**kwargs, "_deferred_msg_mod": msg_mod, "_deferred_loop_idx": loop_idx}
        return upstream_call(self, *args, **kwargs)

    return __call__


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On CUDA without a KV cache, runs the fused ``[B, S, H]`` Triton causal convolution (with native packed-doc and
    padding support). On CPU or with a KV cache, runs the upstream forward or packed-doc subtraction."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if (
            hidden_states.is_cuda
            and cache is None
            and self.conv1d.bias is None
            and kwargs.get("seq_idx") is None
            and env_flag("HALO_INKLING2_TRITON_OPS", default=True)
        ):
            pos = self.document_positions if taps else None
            return inkling2_short_conv(
                hidden_states, self.conv1d.weight.squeeze(1), position_ids=pos, conv_mask=conv_mask
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On CUDA without a KV cache, runs the fused ``[B, S, H]`` Triton dynamic causal convolution (eliminating the
    ``[B, S, H, K]`` unfolded fp32 tensor). On CPU or with a KV cache, runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if (
            hidden_states.is_cuda
            and cache is None
            and kwargs.get("seq_idx") is None
            and env_flag("HALO_INKLING2_TRITON_OPS", default=True)
        ):
            batch_size, seq_len, _ = hidden_states.shape
            dyn_w = self.weight_proj(dynamic_input).view(batch_size, seq_len, self.num_heads, self.conv_kernel_size)
            pos = self.document_positions if taps else None
            return inkling2_dynamic_short_conv(
                hidden_states, self.static_weight, dyn_w, position_ids=pos, conv_mask=conv_mask
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    swiglu = cls("SoftcappedSwiGLU")
    patch_layer_forward(swiglu, _softcapped_swiglu_forward(swiglu.forward))
    for opt_name, wrapper in (
        ("UnweightedRMSNorm", _unweighted_rmsnorm_forward),
        ("QueryProjection", _query_projection_forward),
        ("KeyValueProjection", _kv_projection_forward),
        ("GatedOutputProjection", _gated_output_projection_forward),
        ("L2Clip", _l2_clip_forward),
        ("ScaledL2Clip", _scaled_l2_clip_forward),
        ("LogScaledL2Clip", _log_scaled_l2_clip_forward),
        ("Experts", _experts_forward),
    ):
        target = getattr(modeling, f"{prefix}{opt_name}", None)
        if target is not None:
            patch_layer_forward(target, wrapper(target.forward))
    output_cls = cls("CausalLMOutputWithPast")
    for lm_name, is_mm in (("ForCausalLM", False), ("ForConditionalGeneration", True)):
        lm_cls = cls(lm_name)
        patch_layer_forward(lm_cls, _fused_head_causal_lm_forward(lm_cls.forward, output_cls, multimodal=is_mm))
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
        text_model = inkling2_loop_modeling.Inkling2LoopTextModel
        patch_layer_forward(text_model, _loop_text_model_forward(text_model.forward))
        for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
            loop_cls = getattr(inkling2_loop_modeling, f"Inkling2Loop{name}")
            loop_cls.__call__ = _loop_layer_call(loop_cls.__call__)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
