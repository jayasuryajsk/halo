"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import gc
import math
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _torch_ckpt
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag, env_float
from halo.kernels.inkling2_head import inkling2_fused_linear_softcap_ce
from halo.kernels.inkling2_moe import inkling2_grouped_moe_forward
from halo.kernels.inkling2_ops import (
    inkling2_add_cast,
    inkling2_dual_rmsnorm_cat,
    inkling2_dynamic_short_conv,
    inkling2_fused_message_gate,
    inkling2_l2_clip,
    inkling2_message_gate_mix,
    inkling2_rmsnorm_cast,
    inkling2_short_conv,
    inkling2_sigmoid_gate_mul,
    inkling2_unweighted_rmsnorm,
)
from halo.kernels.inkling2_residuals import (
    inkling2_block_attention_residual,
    inkling2_block_attention_residual_unbind,
)
from halo.kernels.inkling2_swiglu import inkling2_softcapped_swiglu
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
)
from halo.models.gradient_checkpointing import patch_layer_forward, scoped_checkpoint_func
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
# Thread-local selective gradient-checkpointing state on CUDA: holds ``[call_idx, skip_set]`` while inside
# ``Inkling2LoopTextModel.forward`` so passes fitting within VRAM skip redundant backward recomputation.
_SELECTIVE_GC_TLS = threading.local()
# Lazily cached packed frozen weights for fused MessageGate dual-proj and fused QKVRS[GKVw]/QRS[G] attention projections.
_PACKED_FM_ATTR = "_inkling2_packed_fm"
_PACKED_QKVRS_ATTR = "_inkling2_packed_qkvrs"
_PACKED_QKVRSG_ATTR = "_inkling2_packed_qkvrsg"
_PACKED_QKVRSGKVW_ATTR = "_inkling2_packed_qkvrsgkvw"
_PACKED_QRS_ATTR = "_inkling2_packed_qrs"
_PACKED_QRSG_ATTR = "_inkling2_packed_qrsg"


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
        return inkling2_block_attention_residual_unbind(
            block_states, partial_block_states, queries, eps=self.norm.eps
        )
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


def _packed_frozen_fm(mod: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Lazily pack frozen ``[forget_gate_proj; message_gate_proj]`` weights (and optional biases) for one fused GEMM."""
    fg = mod.forget_gate_proj
    mg = mod.message_gate_proj
    if (
        type(fg) is not nn.Linear
        or type(mg) is not nn.Linear
        or fg.weight.requires_grad
        or mg.weight.requires_grad
        or (fg.bias is not None and fg.bias.requires_grad)
        or (mg.bias is not None and mg.bias.requires_grad)
        or (fg.bias is None) != (mg.bias is None)
        or hasattr(fg.weight, "_local_tensor")
        or hasattr(mg.weight, "_local_tensor")
        or fg.weight.dtype != mg.weight.dtype
        or fg.weight.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not fg.weight.is_cuda
    ):
        return None
    fw, mw = fg.weight, mg.weight
    fb, mb = fg.bias, mg.bias
    key = (
        fw.data_ptr(),
        fw._version,
        mw.data_ptr(),
        mw._version,
        None if fb is None else (fb.data_ptr(), fb._version),
        None if mb is None else (mb.data_ptr(), mb._version),
    )
    cached = getattr(mod, _PACKED_FM_ATTR, None)
    if cached is None or cached[0] != key:
        packed_w = torch.cat([fw.detach(), mw.detach()], dim=0).contiguous()
        packed_b = torch.cat([fb.detach(), mb.detach()], dim=0).contiguous() if fb is not None else None
        setattr(mod, _PACKED_FM_ATTR, (key, (packed_w, packed_b)))
        return packed_w, packed_b
    return cached[1]


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. On CUDA uses single-node fused
    ``inkling2_fused_message_gate`` when frozen (saving ~107 MiB/1k tok per looped layer and eliminating
    ``chunk``/``cat`` copies), or falls back to modular Triton kernels when adapted/trainable."""
    if hidden_states.is_cuda and env_flag("HALO_INKLING2_TRITON_OPS", default=True):
        packed_fm = _packed_frozen_fm(self)
        dp = self.down_proj
        if (
            packed_fm is not None
            and type(dp) is nn.Linear
            and not dp.weight.requires_grad
            and (dp.bias is None or not dp.bias.requires_grad)
            and not hasattr(dp.weight, "_local_tensor")
            and dp.weight.is_cuda
        ):
            w_fm, b_fm = packed_fm
            return inkling2_fused_message_gate(
                hidden_states,
                message,
                dp.weight.detach(),
                dp.bias.detach() if dp.bias is not None else None,
                w_fm,
                b_fm,
                self.norm.eps,
            )
        gate_in = inkling2_dual_rmsnorm_cat(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype)
        gate_hidden_states = self.down_proj(gate_in).float()
        if packed_fm is not None:
            w_fm, b_fm = packed_fm
            fm = F.linear(gate_hidden_states.to(w_fm.dtype), w_fm, b_fm).float()
            forget_raw, message_raw = fm.chunk(2, dim=-1)
        else:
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
            act_fn = getattr(self, "act_fn", None)
            gate_cap = getattr(getattr(act_fn, "gate_softcap", None), "softcap", None)
            up_cap = getattr(getattr(act_fn, "up_softcap", None), "softcap", None)
            return inkling2_grouped_moe_forward(
                hidden_states,
                top_k_index,
                top_k_weights,
                self.gate_up_proj,
                self.down_proj,
                self._apply_gate,
                self.num_experts,
                gate_cap=gate_cap,
                up_cap=up_cap,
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


# Full-step CUDA Graph cache on ``ForCausalLM`` / ``ForConditionalGeneration`` for single-GPU static-shape training.
_CUDA_GRAPH_CACHE_ATTR = "_inkling2_cuda_graph_cache"
_CUDA_GRAPH_MAX_TRAINABLE_PARAMS = 128_000_000


class _CUDAGraphedCausalLMFn(torch.autograd.Function):
    """Replay a captured forward/backward CUDA Graph pair sharing one memory pool, exposing exact gradients to
    PyTorch autograd for every trainable parameter so standard ``Trainer`` / ``AdamW`` / grad-accumulation work."""

    @staticmethod
    def forward(
        ctx,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None,
        shift_labels: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        entry: dict,
        *trainable_params: torch.Tensor,
    ):
        entry["static_input_ids"].copy_(input_ids)
        if labels is not None:
            entry["static_labels"].copy_(labels)
        if shift_labels is not None:
            entry["static_shift_labels"].copy_(shift_labels)
        if position_ids is not None:
            entry["static_position_ids"].copy_(position_ids)
        if attention_mask is not None:
            entry["static_attention_mask"].copy_(attention_mask)
        entry["fwd_graph"].replay()
        ctx.entry = entry
        loss_out = entry["static_loss"].clone()
        acc = entry["static_token_accuracy"]
        acc_out = acc.clone() if acc is not None else entry["dummy_acc"]
        return loss_out, acc_out

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, grad_acc):
        entry = ctx.entry
        entry["static_grad_loss"].copy_(grad_loss)
        entry["bwd_graph"].replay()
        return (None, None, None, None, None, None, *entry["static_grads"])


def _has_active_dropout(model: nn.Module) -> bool:
    for mod in model.modules():
        if isinstance(mod, nn.Dropout) and mod.p > 0.0 and mod.training:
            return True
        if getattr(mod, "attention_dropout", 0.0) != 0.0:
            return True
    return False


def _eager_fused_head_core(
    model: nn.Module,
    input_ids,
    attention_mask,
    position_ids,
    cache,
    inputs_embeds,
    labels,
    shift_labels,
    use_cache,
    reduction: str,
    return_token_accuracy: bool,
    extra_kwargs: dict,
):
    outputs = model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        **extra_kwargs,
    )
    hidden_states = outputs.last_hidden_state
    if shift_labels is None:
        shift_hidden = hidden_states[..., :-1, :].contiguous().reshape(-1, hidden_states.shape[-1])
        shift_targets = labels[..., 1:].contiguous().reshape(-1)
    else:
        shift_hidden = hidden_states.contiguous().reshape(-1, hidden_states.shape[-1])
        shift_targets = shift_labels.contiguous().reshape(-1)

    weight = model.lm_head.weight
    if not weight.requires_grad:
        weight = weight.detach()

    loss, pred_tokens = inkling2_fused_linear_softcap_ce(
        shift_hidden,
        weight,
        shift_targets,
        softcap=model.logit_softcap.softcap,
        ignore_index=-100,
        reduction=reduction,
        chunk_size=1024,
        return_predicted_tokens=return_token_accuracy,
    )
    if return_token_accuracy:
        valid = shift_targets != -100
        token_accuracy = ((pred_tokens == shift_targets) & valid).sum() / valid.sum().clamp(min=1)
    else:
        token_accuracy = None
    return outputs, loss, token_accuracy


def _can_use_cuda_graph(
    model: nn.Module,
    input_ids,
    inputs_embeds,
    cache,
    kwargs: dict,
) -> tuple[torch.Tensor, ...] | None:
    if (
        not env_flag("HALO_INKLING2_CUDA_GRAPH", default=True)
        or not model.training
        or not torch.is_grad_enabled()
        or not isinstance(input_ids, torch.Tensor)
        or not input_ids.is_cuda
        or input_ids.ndim != 2
        or input_ids.numel() > 8192
        or inputs_embeds is not None
        or cache is not None
        or torch.cuda.is_current_stream_capturing()
        or torch.compiler.is_compiling()
        or kwargs.get("pixel_values") is not None
        or kwargs.get("pixel_values_videos") is not None
        or kwargs.get("output_attentions")
        or kwargs.get("output_hidden_states")
        or kwargs.get("output_router_logits")
        or any(isinstance(v, torch.Tensor) for v in kwargs.values())
    ):
        return None
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        if torch.distributed.get_world_size() > 1:
            return None
    trainable = tuple(p for p in model.parameters() if p.requires_grad)
    if not trainable:
        return None
    total_numel = 0
    for p in trainable:
        if not p.is_cuda or hasattr(p, "_local_tensor"):
            return None
        total_numel += p.numel()
        if total_numel > _CUDA_GRAPH_MAX_TRAINABLE_PARAMS:
            return None
    return trainable


def _capture_causal_lm_graph(
    model: nn.Module,
    trainable: tuple[torch.Tensor, ...],
    stream: torch.cuda.Stream,
    input_ids: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    use_cache,
    reduction: str,
    return_token_accuracy: bool,
    extra_kwargs: dict,
) -> dict:
    # Temporarily enforce non-reentrant checkpointing during graph capture (bit-identical math, CUDAGraph-safe).
    saved_ckpt_funcs: list[tuple[nn.Module, object]] = []
    non_reentrant_fn = scoped_checkpoint_func(functools.partial(_torch_ckpt.checkpoint, use_reentrant=False))
    for mod in model.modules():
        if isinstance(mod, GradientCheckpointingLayer) and getattr(mod, "gradient_checkpointing", False):
            saved_ckpt_funcs.append((mod, mod._gradient_checkpointing_func))
            mod._gradient_checkpointing_func = non_reentrant_fn
    try:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # 1 warmup fwd + autograd.grad on `stream` compiles kernels & binds AccumulateGrad nodes to `stream`.
            _, w_loss, _ = _eager_fused_head_core(
                model,
                input_ids,
                attention_mask,
                position_ids,
                None,
                None,
                labels,
                shift_labels,
                use_cache,
                reduction,
                return_token_accuracy,
                extra_kwargs,
            )
            _ = torch.autograd.grad(w_loss, trainable, allow_unused=True)
            del w_loss
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()

        pool = torch.cuda.graph_pool_handle()
        s_inp = input_ids.clone()
        s_lab = labels.clone() if labels is not None else None
        s_slab = shift_labels.clone() if shift_labels is not None else None
        s_pos = position_ids.clone() if position_ids is not None else None
        s_mask = attention_mask.clone() if attention_mask is not None else None
        s_grad_loss = torch.ones((), dtype=torch.float32, device=input_ids.device)
        dummy_acc = torch.zeros((), dtype=torch.float32, device=input_ids.device)

        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(fwd_graph, pool=pool, stream=stream):
            _, s_loss, s_acc = _eager_fused_head_core(
                model,
                s_inp,
                s_mask,
                s_pos,
                None,
                None,
                s_lab,
                s_slab,
                use_cache,
                reduction,
                return_token_accuracy,
                extra_kwargs,
            )
        with torch.cuda.graph(bwd_graph, pool=pool, stream=stream):
            s_grads = torch.autograd.grad(
                s_loss,
                trainable,
                grad_outputs=s_grad_loss,
                allow_unused=True,
            )
        torch.cuda.synchronize()
        return {
            "pool": pool,
            "fwd_graph": fwd_graph,
            "bwd_graph": bwd_graph,
            "static_input_ids": s_inp,
            "static_labels": s_lab,
            "static_shift_labels": s_slab,
            "static_position_ids": s_pos,
            "static_attention_mask": s_mask,
            "static_loss": s_loss,
            "static_token_accuracy": s_acc,
            "static_grad_loss": s_grad_loss,
            "static_grads": s_grads,
            "dummy_acc": dummy_acc,
            "param_ptrs": tuple(p.data_ptr() for p in trainable),
        }
    finally:
        for mod, orig_fn in saved_ckpt_funcs:
            mod._gradient_checkpointing_func = orig_fn


def _fused_head_causal_lm_forward(upstream, output_cls, *, multimodal: bool):
    """Chunked fused linear + softcap cross-entropy on CUDA training forwards with labels, avoiding the
    ``[B, S, V]`` fp32 logits allocation while matching ``logit_softcap(lm_head(h).float())``. When single-GPU
    static-shape training qualifies, captures forward+backward in a shared-pool CUDA Graph to eliminate Python
    kernel-launch overhead."""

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
        reduction = "sum" if num_items_in_batch is not None else "mean"

        # Fast path: single-GPU full-step CUDA Graph (eliminates ~13k Python kernel launches/step).
        trainable = _can_use_cuda_graph(self, input_ids, inputs_embeds, cache, kwargs)
        if trainable is not None:
            state = getattr(self, _CUDA_GRAPH_CACHE_ATTR, None)
            if state is None:
                state = {"stream": torch.cuda.Stream(), "entries": {}, "failed": set(), "no_dropout": not _has_active_dropout(self)}
                setattr(self, _CUDA_GRAPH_CACHE_ATTR, state)
            if state["no_dropout"]:
                key = (
                    tuple(input_ids.shape),
                    None if labels is None else (tuple(labels.shape), labels.dtype),
                    None if shift_labels is None else (tuple(shift_labels.shape), shift_labels.dtype),
                    None if position_ids is None else (tuple(position_ids.shape), position_ids.dtype),
                    None if attention_mask is None else (tuple(attention_mask.shape), attention_mask.dtype),
                    reduction,
                    return_token_accuracy,
                    bool(use_cache),
                    tuple(sorted(kwargs.keys())),
                )
                if key not in state["failed"]:
                    entry = state["entries"].get(key)
                    cur_ptrs = tuple(p.data_ptr() for p in trainable)
                    if entry is not None and entry["param_ptrs"] != cur_ptrs:
                        state["entries"].pop(key, None)
                        entry = None
                    if entry is None and not state["entries"]:
                        try:
                            entry = _capture_causal_lm_graph(
                                self,
                                trainable,
                                state["stream"],
                                input_ids,
                                labels,
                                shift_labels,
                                position_ids,
                                attention_mask,
                                use_cache,
                                reduction,
                                return_token_accuracy,
                                kwargs,
                            )
                            state["entries"][key] = entry
                        except Exception:
                            state["failed"].add(key)
                            gc.collect()
                            torch.cuda.empty_cache()
                            entry = None
                    if entry is not None:
                        loss, acc_out = _CUDAGraphedCausalLMFn.apply(
                            input_ids,
                            labels,
                            shift_labels,
                            position_ids,
                            attention_mask,
                            entry,
                            *trainable,
                        )
                        token_accuracy = acc_out if return_token_accuracy else None
                        if num_items_in_batch is not None:
                            loss = loss / num_items_in_batch
                        out_kwargs = {
                            "loss": loss,
                            "logits": None,
                            "cache": None,
                            "hidden_states": None,
                            "attentions": None,
                            "router_logits": None,
                        }
                        if multimodal:
                            out_kwargs["image_outputs"] = None
                            out_kwargs["video_outputs"] = None
                        result = output_cls(**out_kwargs)
                        if token_accuracy is not None:
                            result.token_accuracy = token_accuracy
                        if return_dict is False:
                            return result.to_tuple()
                        return result

        outputs, loss, token_accuracy = _eager_fused_head_core(
            self,
            input_ids,
            attention_mask,
            position_ids,
            cache,
            inputs_embeds,
            labels,
            shift_labels,
            use_cache,
            reduction,
            return_token_accuracy,
            kwargs,
        )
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
        rel_logits = (relative_states @ self.proj).transpose(1, 2)
        if (
            torch.is_grad_enabled()
            and rel_logits.is_cuda
            and (rel_logits.shape[0] * rel_logits.shape[2] > 1024)
            and not torch.compiler.is_compiling()
        ):
            rel_logits._inkling2_rel_source = (relative_states.detach(), self.proj.detach())
        return rel_logits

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


def _extract_frozen_lora(mod: nn.Module, dtype: torch.dtype):
    """Return ``(w_base, w_a, w_b, scaling)`` for a single-adapter no-dropout PEFT ``lora.Linear`` on a frozen
    CUDA ``nn.Linear`` (no bias, no DTensor), else ``None``."""
    active = getattr(mod, "active_adapters", None)
    if active is None or len(active) != 1 or getattr(mod, "merged", True) or getattr(mod, "disable_adapters", True):
        return None
    adapter = active[0]
    base = getattr(mod, "base_layer", None)
    lora_a_map = getattr(mod, "lora_A", None)
    lora_b_map = getattr(mod, "lora_B", None)
    dropout_map = getattr(mod, "lora_dropout", None)
    scaling_map = getattr(mod, "scaling", None)
    if (
        type(base) is not nn.Linear
        or base.bias is not None
        or base.weight.requires_grad
        or hasattr(base.weight, "_local_tensor")
        or lora_a_map is None
        or lora_b_map is None
        or adapter not in lora_a_map
        or adapter not in lora_b_map
        or getattr(mod, "use_dora", {}).get(adapter, False)
        or getattr(mod, "lora_magnitude_vector", None) is not None
        or not isinstance(dropout_map[adapter], nn.Identity)
    ):
        return None
    la = lora_a_map[adapter]
    lb = lora_b_map[adapter]
    if (
        type(la) is not nn.Linear
        or type(lb) is not nn.Linear
        or la.bias is not None
        or lb.bias is not None
        or hasattr(la.weight, "_local_tensor")
        or hasattr(lb.weight, "_local_tensor")
        or not (dtype == base.weight.dtype == la.weight.dtype == lb.weight.dtype)
    ):
        return None
    return base.weight, la.weight, lb.weight, float(scaling_map[adapter])


def _extract_frozen_plain(mod: nn.Module, dtype: torch.dtype) -> torch.Tensor | None:
    if (
        type(mod) is nn.Linear
        and mod.bias is None
        and not mod.weight.requires_grad
        and not hasattr(mod.weight, "_local_tensor")
        and mod.weight.dtype == dtype
    ):
        return mod.weight
    return None


class _FusedMultiLoRALinearFn(torch.autograd.Function):
    """Fuses K frozen-base LoRA projections + M frozen-base plain projections sharing the same input ``x`` into a
    single big base GEMM and a single concatenated LoRA-A GEMM in both forward and backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_base_cat: torch.Tensor, sizes: tuple[int, ...], scalings: tuple[float, ...], *ab):
        k = len(scalings)
        w_as = ab[:k]
        w_bs = ab[k:]
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        if x2.stride(1) != 1:
            x2 = x2.contiguous()

        out_cat = torch.mm(x2, w_base_cat.t())
        a_cat = torch.cat(w_as, dim=0)
        h_cat = torch.mm(x2, a_cat.t())
        ranks = tuple(wa.shape[0] for wa in w_as)
        hs = h_cat.split(ranks, dim=-1)

        off = 0
        outs = []
        for i in range(k):
            sz = sizes[i]
            sl = out_cat[:, off : off + sz]
            sl.addmm_(hs[i], w_bs[i].t(), alpha=scalings[i])
            outs.append(sl.view(*orig_shape[:-1], sz))
            off += sz
        # Trailing plain frozen projections (sink_proj, and optionally o_proj.gate_proj, k/v sconv.weight_proj)
        for sz_plain in sizes[k:]:
            outs.append(out_cat[:, off : off + sz_plain].view(*orig_shape[:-1], sz_plain))
            off += sz_plain

        ctx.save_for_backward(x2, w_base_cat, a_cat, *hs, *w_bs)
        ctx.sizes = sizes
        ctx.scalings = scalings
        ctx.ranks = ranks
        ctx.orig_shape = orig_shape
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grad_outs):
        k = len(ctx.scalings)
        saved = ctx.saved_tensors
        x2, w_base_cat, a_cat = saved[0], saved[1], saved[2]
        hs = saved[3 : 3 + k]
        w_bs = saved[3 + k : 3 + 2 * k]
        n_rows = x2.shape[0]
        do_flats = [
            g.reshape(n_rows, sz) if g is not None else x2.new_zeros(n_rows, sz)
            for g, sz in zip(grad_outs, ctx.sizes, strict=True)
        ]
        do_cat = torch.cat(do_flats, dim=-1)
        dx = torch.mm(do_cat, w_base_cat)

        dh_scaled_list = []
        d_bs: list[torch.Tensor | None] = []
        for i in range(k):
            sc = ctx.scalings[i]
            do_i = do_flats[i]
            dh_i = torch.mm(do_i, w_bs[i])
            dh_scaled_list.append(dh_i * sc)
            d_bs.append(torch.mm(do_i.t(), hs[i] * sc) if ctx.needs_input_grad[4 + k + i] else None)
        dh_scaled_cat = torch.cat(dh_scaled_list, dim=-1)
        dx.addmm_(dh_scaled_cat, a_cat)
        if any(ctx.needs_input_grad[4 : 4 + k]):
            d_a_cat = torch.mm(dh_scaled_cat.t(), x2)
            d_as = [
                da if ctx.needs_input_grad[4 + i] else None
                for i, da in enumerate(d_a_cat.split(ctx.ranks, dim=0))
            ]
        else:
            d_as = [None] * k
        return (dx.view(ctx.orig_shape), None, None, None, *d_as, *d_bs)


def _cached_packed_weights(owner: nn.Module, attr: str, weights: tuple[torch.Tensor, ...]) -> torch.Tensor:
    key = tuple((w.data_ptr(), w._version) for w in weights)
    cached = getattr(owner, attr, None)
    if cached is None or cached[0] != key:
        packed = torch.cat([w.detach() for w in weights], dim=0).contiguous()
        setattr(owner, attr, (key, packed))
        return packed
    return cached[1]


def _fast_attention_forward(
    attn: nn.Module,
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    attn_mask,
    rel_dist,
    conv_mask,
    extra_kwargs: dict,
    *,
    shared_qkv: bool,
) -> torch.Tensor | None:
    """Fused QKVRS[GKVw] (up to 8->1 GEMM on shared-input sliding layers) or QRS[G] (up to 4->1 GEMM on split-input
    layers) attention fast path when running ``inkling2_relative_flex`` with frozen base weights and single-adapter LoRA."""
    if (
        attn.config._attn_implementation != INKLING2_RELATIVE_FLEX
        or getattr(attn, "attention_dropout", 0.0) != 0.0
    ):
        return None
    dtype = q_in.dtype
    q_lora = _extract_frozen_lora(attn.q_proj.linear, dtype)
    r_lora = _extract_frozen_lora(attn.relative_position_bias.linear, dtype)
    s_w = _extract_frozen_plain(attn.sink_proj, dtype)
    if q_lora is None or r_lora is None or s_w is None:
        return None

    o_gate = getattr(attn.o_proj, "gate_proj", None)
    o_lin = getattr(attn.o_proj, "linear", None)
    g_w = _extract_frozen_plain(o_gate, dtype) if (o_gate is not None and o_lin is not None) else None

    pos_ids = extra_kwargs.get("position_ids")
    input_shape = q_in.shape[:-1]
    g_raw: torch.Tensor | None = None
    if shared_qkv:
        k_lora = _extract_frozen_lora(attn.k_proj.linear, dtype)
        v_lora = _extract_frozen_lora(attn.v_proj.linear, dtype)
        if k_lora is None or v_lora is None:
            return None
        k_sconv = attn.k_proj.sconv
        v_sconv = attn.v_proj.sconv
        can_fuse_dyn_conv = (
            extra_kwargs.get("seq_idx") is None
            and hasattr(k_sconv, "static_weight")
            and hasattr(v_sconv, "static_weight")
        )
        kw_w = _extract_frozen_plain(getattr(k_sconv, "weight_proj", None), dtype) if can_fuse_dyn_conv else None
        vw_w = _extract_frozen_plain(getattr(v_sconv, "weight_proj", None), dtype) if can_fuse_dyn_conv else None
        scalings = (q_lora[3], k_lora[3], v_lora[3], r_lora[3])
        if g_w is not None and kw_w is not None and vw_w is not None:
            w_cat = _cached_packed_weights(
                attn,
                _PACKED_QKVRSGKVW_ATTR,
                (q_lora[0], k_lora[0], v_lora[0], r_lora[0], s_w, g_w, kw_w, vw_w),
            )
            sizes = (
                q_lora[0].shape[0],
                k_lora[0].shape[0],
                v_lora[0].shape[0],
                r_lora[0].shape[0],
                s_w.shape[0],
                g_w.shape[0],
                kw_w.shape[0],
                vw_w.shape[0],
            )
            q_raw, k_raw, v_raw, r_raw, s_raw, g_raw, kw_raw, vw_raw = _FusedMultiLoRALinearFn.apply(
                q_in,
                w_cat,
                sizes,
                scalings,
                q_lora[1],
                k_lora[1],
                v_lora[1],
                r_lora[1],
                q_lora[2],
                k_lora[2],
                v_lora[2],
                r_lora[2],
            )
            if pos_ids is not None and pos_ids.dim() == 2 and pos_ids.shape[0] == 1:
                cached_r = getattr(pos_ids, _RESTARTS_ATTR, None)
                conv_pos = pos_ids if (cached_r is None or cached_r) else None
            else:
                conv_pos = None
            k_states = inkling2_dynamic_short_conv(
                k_raw,
                k_sconv.static_weight,
                kw_raw.view(*input_shape, k_sconv.num_heads, k_sconv.conv_kernel_size),
                position_ids=conv_pos,
                conv_mask=conv_mask,
            )
            v_states = inkling2_dynamic_short_conv(
                v_raw,
                v_sconv.static_weight,
                vw_raw.view(*input_shape, v_sconv.num_heads, v_sconv.conv_kernel_size),
                position_ids=conv_pos,
                conv_mask=conv_mask,
            )
        elif g_w is not None:
            w_cat = _cached_packed_weights(
                attn, _PACKED_QKVRSG_ATTR, (q_lora[0], k_lora[0], v_lora[0], r_lora[0], s_w, g_w)
            )
            sizes = (
                q_lora[0].shape[0],
                k_lora[0].shape[0],
                v_lora[0].shape[0],
                r_lora[0].shape[0],
                s_w.shape[0],
                g_w.shape[0],
            )
            q_raw, k_raw, v_raw, r_raw, s_raw, g_raw = _FusedMultiLoRALinearFn.apply(
                q_in,
                w_cat,
                sizes,
                scalings,
                q_lora[1],
                k_lora[1],
                v_lora[1],
                r_lora[1],
                q_lora[2],
                k_lora[2],
                v_lora[2],
                r_lora[2],
            )
            k_states = k_sconv(k_raw, k_in, cache=None, conv_mask=conv_mask, cache_offset=0, **extra_kwargs)
            v_states = v_sconv(v_raw, v_in, cache=None, conv_mask=conv_mask, cache_offset=0, **extra_kwargs)
        else:
            w_cat = _cached_packed_weights(
                attn, _PACKED_QKVRS_ATTR, (q_lora[0], k_lora[0], v_lora[0], r_lora[0], s_w)
            )
            sizes = (q_lora[0].shape[0], k_lora[0].shape[0], v_lora[0].shape[0], r_lora[0].shape[0], s_w.shape[0])
            q_raw, k_raw, v_raw, r_raw, s_raw = _FusedMultiLoRALinearFn.apply(
                q_in,
                w_cat,
                sizes,
                scalings,
                q_lora[1],
                k_lora[1],
                v_lora[1],
                r_lora[1],
                q_lora[2],
                k_lora[2],
                v_lora[2],
                r_lora[2],
            )
            k_states = k_sconv(k_raw, k_in, cache=None, conv_mask=conv_mask, cache_offset=0, **extra_kwargs)
            v_states = v_sconv(v_raw, v_in, cache=None, conv_mask=conv_mask, cache_offset=0, **extra_kwargs)
        k_states = attn.k_proj.norm(k_states.view(*k_states.shape[:-1], -1, attn.k_proj.head_dim)).transpose(1, 2)
        v_states = attn.v_proj.norm(v_states.view(*v_states.shape[:-1], -1, attn.v_proj.head_dim)).transpose(1, 2)
    else:
        scalings = (q_lora[3], r_lora[3])
        if g_w is not None:
            w_cat = _cached_packed_weights(attn, _PACKED_QRSG_ATTR, (q_lora[0], r_lora[0], s_w, g_w))
            sizes = (q_lora[0].shape[0], r_lora[0].shape[0], s_w.shape[0], g_w.shape[0])
            q_raw, r_raw, s_raw, g_raw = _FusedMultiLoRALinearFn.apply(
                q_in,
                w_cat,
                sizes,
                scalings,
                q_lora[1],
                r_lora[1],
                q_lora[2],
                r_lora[2],
            )
        else:
            w_cat = _cached_packed_weights(attn, _PACKED_QRS_ATTR, (q_lora[0], r_lora[0], s_w))
            sizes = (q_lora[0].shape[0], r_lora[0].shape[0], s_w.shape[0])
            q_raw, r_raw, s_raw = _FusedMultiLoRALinearFn.apply(
                q_in,
                w_cat,
                sizes,
                scalings,
                q_lora[1],
                r_lora[1],
                q_lora[2],
                r_lora[2],
            )
        k_states = attn.k_proj(k_in, cache=None, conv_mask=conv_mask, cache_offset=0, **extra_kwargs)
        v_states = attn.v_proj(v_in, cache=None, conv_mask=conv_mask, cache_offset=0, **extra_kwargs)

    q_states = attn.q_proj.norm(q_raw.view(*input_shape, -1, attn.q_proj.head_dim), pos_ids).transpose(1, 2)
    rpb = attn.relative_position_bias
    rel_states = rpb.norm(r_raw.view(*input_shape, rpb.num_heads, -1), pos_ids)
    position_bias = (rel_states @ rpb.proj).transpose(1, 2)
    if (
        torch.is_grad_enabled()
        and position_bias.is_cuda
        and (position_bias.shape[0] * position_bias.shape[2] > 1024)
        and not torch.compiler.is_compiling()
    ):
        position_bias._inkling2_rel_source = (rel_states.detach(), rpb.proj.detach())
    sinks = s_raw.transpose(1, 2).unsqueeze(-1)

    attn_out, _ = inkling2_relative_flex_attention(
        attn,
        q_states,
        k_states,
        v_states,
        attn_mask,
        attn.scaling,
        sliding_window=getattr(attn, "sliding_window", None),
        position_bias=position_bias,
        sinks=sinks,
        position_ids=pos_ids,
    )
    if g_raw is not None:
        return _fast_linear(o_lin, inkling2_sigmoid_gate_mul(attn_out.reshape(*input_shape, -1), g_raw))
    return attn.o_proj(attn_out.reshape(*input_shape, -1), q_in)


def _decoder_layer_fast_body(
    self,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    messages: torch.Tensor | None,
    kwargs: dict,
) -> torch.Tensor:
    """Unified CUDA fast body for all four Inkling 2 / Inkling-2-Mini decoder layer classes: fuses
    ``RMSNorm(...).to(dtype)``, QKVRS/QRS attention projections, and both residual cast-adds."""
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
        fast_out = _fast_attention_forward(
            self.self_attn, q_in, k_in, v_in, attn_mask, rel_dist, conv_mask, extra_kwargs, shared_qkv=False
        )
        if fast_out is not None:
            hidden_states = fast_out
        else:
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
                shared = True
            else:
                qm, km, vm, mlpm = messages.unbind(-2)
                q_in = _norm_to_dtype(self.input_layernorm, self.q_message_gate(hidden_states, qm), dtype)
                k_in = _norm_to_dtype(self.input_layernorm, self.k_message_gate(hidden_states, km), dtype)
                v_in = _norm_to_dtype(self.input_layernorm, self.v_message_gate(hidden_states, vm), dtype)
                shared = False
            fast_out = _fast_attention_forward(
                self.self_attn, q_in, k_in, v_in, attn_mask, rel_dist, conv_mask, extra_kwargs, shared_qkv=shared
            )
            if fast_out is not None:
                hidden_states = fast_out
            else:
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
            fast_out = _fast_attention_forward(
                self.self_attn, q_in, q_in, q_in, attn_mask, rel_dist, conv_mask, extra_kwargs, shared_qkv=True
            )
            if fast_out is not None:
                hidden_states = fast_out
            else:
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


def _selective_gc_skip_set(model: nn.Module, n_tokens: int, seq_len: int, device: torch.device) -> set[int]:
    """Choose which decoder-layer call indices can skip gradient checkpointing on CUDA without risking OOM.

    Always returns an empty set for ``n_tokens > 8192`` so 16k/32k retain full checkpointing. Prioritizes
    skipping full-attention passes when ``seq_len > 1024`` (heaviest to recompute) and sliding-attention passes
    when ``seq_len <= 1024`` (lowest VRAM per pass), using per-layer-type empirical activation costs (sliding
    vs full) with a token-scaled safety margin below total device VRAM.
    """
    if n_tokens > 8192 or n_tokens <= 0 or not env_flag("HALO_INKLING2_SELECTIVE_GC", default=True):
        return set()
    total_gib = torch.cuda.get_device_properties(device).total_memory / 2**30
    cap_gib = env_float("HALO_INKLING2_SELECTIVE_GC_MAX_GIB", default=0.0)
    if cap_gib > 0.0:
        total_gib = min(total_gib, cap_gib)
    alloc_gib = torch.cuda.memory_allocated(device) / 2**30
    scale = n_tokens / 1024.0
    margin_gib = 6.5 + 0.45 * scale
    budget_gib = max(0.0, total_gib - alloc_gib - margin_gib)
    if budget_gib <= 0.0:
        return set()
    # Empirical per-pass activation footprint with fused frozen MoE + fused frozen MessageGate + rel_logits compression:
    # sliding passes (~0.215 GiB/1k tok) vs full passes (~0.235 GiB/1k tok).
    cost_sliding = 0.215 * scale
    cost_full = 0.235 * scale
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    loop_start = int(getattr(cfg, "loop_layer_index_start", 0))
    loop_end = int(getattr(cfg, "loop_layer_index_end", 0))
    loop_passes = int(getattr(cfg, "loop_num_passes", 1))
    layer_types = getattr(cfg, "layer_types", ())
    schedule: list[tuple[int, bool]] = []
    call_idx = 0
    for i in range(loop_start):
        is_full = i < len(layer_types) and layer_types[i] == "hybrid"
        schedule.append((call_idx, is_full))
        call_idx += 1
    for _ in range(loop_passes):
        for i in range(loop_start, loop_end):
            is_full = i < len(layer_types) and layer_types[i] == "hybrid"
            schedule.append((call_idx, is_full))
            call_idx += 1
    for i in range(loop_end, n_layers):
        is_full = i < len(layer_types) and layer_types[i] == "hybrid"
        schedule.append((call_idx, is_full))
        call_idx += 1
    full_calls = [(c, True) for c, is_full in schedule if is_full]
    sliding_calls = [(c, False) for c, is_full in schedule if not is_full]
    ordered = (full_calls + sliding_calls) if seq_len > 1024 else (sliding_calls + full_calls)
    selected: set[int] = set()
    spent = 0.0
    for c, is_full in ordered:
        cost = cost_full if is_full else cost_sliding
        if spent + cost <= budget_gib:
            selected.add(c)
            spent += cost
    return selected


def _loop_text_model_forward(upstream):
    """Defers ``message_input`` into each looped layer's checkpoint boundary during gradient-checkpointed training
    and activates VRAM-budgeted selective checkpointing on CUDA for small-to-medium token budgets."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        pos_ids = kwargs.get("position_ids")
        if (
            isinstance(pos_ids, torch.Tensor)
            and pos_ids.dim() == 2
            and pos_ids.shape[0] * pos_ids.shape[1] >= 8192
            and getattr(pos_ids, _RESTARTS_ATTR, None) is None
        ):
            if torch.cuda.is_current_stream_capturing():
                setattr(pos_ids, _RESTARTS_ATTR, pos_ids.shape[-1] > 1)
            else:
                setattr(pos_ids, _RESTARTS_ATTR, pos_ids.shape[-1] > 1 and bool((pos_ids[..., 1:] == 0).any()))
        active_gc = (
            self.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and kwargs.get("cache") is None
            and kwargs.get("past_key_values") is None
        )
        if not active_gc:
            return upstream(self, *args, **kwargs)

        defer = env_flag("HALO_INKLING2_CHECKPOINT_MESSAGES", default=True)
        inp = args[0] if args else kwargs.get("input_ids")
        if inp is None:
            inp = kwargs.get("inputs_embeds")
        skip_set: set[int] = set()
        if isinstance(inp, torch.Tensor) and inp.is_cuda:
            seq_len = int(inp.shape[1]) if inp.ndim >= 2 else int(inp.numel())
            n_tokens = int(inp.shape[0] * inp.shape[1]) if inp.ndim >= 2 else int(inp.numel())
            skip_set = _selective_gc_skip_set(self, n_tokens, seq_len, inp.device)

        prev_tls = getattr(_SELECTIVE_GC_TLS, "state", None)
        if skip_set:
            _SELECTIVE_GC_TLS.state = [0, skip_set]
        if defer:
            setattr(self.message_input, _DEFER_MSG_ATTR, True)
        try:
            return upstream(self, *args, **kwargs)
        finally:
            if defer:
                setattr(self.message_input, _DEFER_MSG_ATTR, False)
            _SELECTIVE_GC_TLS.state = prev_tls

    return forward


def _decoder_layer_call(upstream_call):
    """Applies VRAM-budgeted selective checkpoint skipping (CUDA only) and unpacks any deferred message handle
    before ``GradientCheckpointingLayer.__call__``."""

    @functools.wraps(upstream_call)
    def __call__(self, *args, **kwargs):
        if len(args) >= 3 and getattr(args[2], _DEFERRED_MSG_ATTR, None) is not None:
            msg_mod, prev_blocks, prev_hidden, loop_idx = getattr(args[2], _DEFERRED_MSG_ATTR)
            args = (args[0], args[1], prev_blocks, prev_hidden, *args[3:])
            kwargs = {**kwargs, "_deferred_msg_mod": msg_mod, "_deferred_loop_idx": loop_idx}
        state = getattr(_SELECTIVE_GC_TLS, "state", None)
        if state is not None and self.gradient_checkpointing and self.training:
            idx = state[0]
            state[0] = idx + 1
            if idx in state[1]:
                self.gradient_checkpointing = False
                try:
                    return upstream_call(self, *args, **kwargs)
                finally:
                    self.gradient_checkpointing = True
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
        if (
            hidden_states.is_cuda
            and cache is None
            and self.conv1d.bias is None
            and kwargs.get("seq_idx") is None
            and env_flag("HALO_INKLING2_TRITON_OPS", default=True)
        ):
            doc_pos = getattr(self, "document_positions", None)
            if doc_pos is not None and doc_pos.dim() == 2 and doc_pos.shape[0] == 1:
                cached_r = getattr(doc_pos, _RESTARTS_ATTR, None)
                pos = doc_pos if (cached_r is None or cached_r) else None
            else:
                pos = None
            return inkling2_short_conv(
                hidden_states, self.conv1d.weight.squeeze(1), position_ids=pos, conv_mask=conv_mask
            )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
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
        if (
            hidden_states.is_cuda
            and cache is None
            and kwargs.get("seq_idx") is None
            and env_flag("HALO_INKLING2_TRITON_OPS", default=True)
        ):
            batch_size, seq_len, _ = hidden_states.shape
            dyn_w = self.weight_proj(dynamic_input).view(batch_size, seq_len, self.num_heads, self.conv_kernel_size)
            doc_pos = getattr(self, "document_positions", None)
            if doc_pos is not None and doc_pos.dim() == 2 and doc_pos.shape[0] == 1:
                cached_r = getattr(doc_pos, _RESTARTS_ATTR, None)
                pos = doc_pos if (cached_r is None or cached_r) else None
            else:
                pos = None
            return inkling2_dynamic_short_conv(
                hidden_states, self.static_weight, dyn_w, position_ids=pos, conv_mask=conv_mask
            )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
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
        for name in ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
            layer_cls = getattr(inkling2_loop_modeling, f"Inkling2Loop{name}")
            layer_cls.__call__ = _decoder_layer_call(layer_cls.__call__)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
