"""Thinking Machines Inkling 2 Mini (``inkling2_loop`` / ``inkling2_loop_text``).

Looped MoE decoder architecture with:

* **Looped middle core:** physical layers ``[loop_start, loop_end)`` execute
  ``loop_num_passes`` times (default 3 passes over layers 6..17 -> 48 logical
  steps from 24 physical layers).
* **Block Attention Residuals:** every ``n_layers_per_attn_res_block`` layers
  appends its input into ``block_states``, which downstream layers and
  ``final_input`` attend over.
* **Cross-loop messages:** passes ``>= 1`` restart from ``(pre_loop_hidden,
  pre_loop_blocks)`` and read the previous pass's loop block outputs via
  ``message_input`` (kept on every worker replica as a tiny IO parameter).
* **Normed embedding + logit softcap:** ``embed_tokens`` applies an RMSNorm
  after lookup, and ``lm_head`` applies ``cap * tanh(logits / cap)``.
"""

from __future__ import annotations

import math
import sys
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .base import ChunkContext, Replica, ScheduleStep
from .hf_decoder import HFDecoderAdapter, _detached_copy


class Inkling2LoopAdapter(HFDecoderAdapter):
    name = "inkling2-loop"
    model_types = ("inkling2_loop", "inkling2_loop_text")
    uses_rotary = False
    supports_packing = True

    def __init__(self, model: nn.Module) -> None:
        super().__init__(model)
        self.loop_start = int(self.config.loop_layer_index_start)
        self.loop_end = int(self.config.loop_layer_index_end)
        self.loop_passes = int(self.config.loop_num_passes)
        self.block_size = int(self.config.n_layers_per_attn_res_block)
        self._schedule = self._build_schedule()
        self._flash_enabled = False
        self._halo_triton_enabled = False
        _install_packed_short_conv()

    def new_layer(self, index: int) -> nn.Module:
        layer = super().new_layer(index)
        if self._halo_triton_enabled:
            attn = getattr(layer, "self_attn", None)
            rpb = getattr(attn, "relative_position_bias", None)
            if rpb is not None:
                rpb.emits_compact_logits = True
        return layer

    def _build_schedule(self) -> list[ScheduleStep]:
        steps: list[ScheduleStep] = []
        n = self.num_layers()
        for i in range(self.loop_start):
            steps.append(ScheduleStep(layer=i, pass_index=0, loop_layer_index=0))
        for p in range(self.loop_passes):
            for offset, i in enumerate(range(self.loop_start, self.loop_end)):
                steps.append(ScheduleStep(layer=i, pass_index=p, loop_layer_index=offset))
        for i in range(self.loop_end, n):
            steps.append(ScheduleStep(layer=i, pass_index=0, loop_layer_index=0))
        return steps

    # ------------------------------------------------------------ structure
    def execution_schedule(self) -> list[ScheduleStep]:
        return list(self._schedule)

    def set_loop_passes(self, num_passes: int) -> None:
        """Dynamically change loop pass count (e.g. k in {3, 4, 5, 6}) for DeepLoop training."""
        k = int(num_passes)
        if k < 1:
            raise ValueError(f"num_passes must be >= 1, got {k}")
        if k == self.loop_passes:
            return
        self.loop_passes = k
        if hasattr(self.config, "loop_num_passes"):
            self.config.loop_num_passes = k
        self._schedule = self._build_schedule()

    def logit_softcap(self) -> float | None:
        cap = getattr(self.config, "final_logit_softcapping", None)
        return float(cap) if cap else None

    def layer_signature(self, index: int) -> str:
        base = super().layer_signature(index)
        boundary = int(bool(getattr(self.layers[index], "is_block_boundary", False)))
        return f"{base}|boundary={boundary}"

    # ------------------------------------------------------------------ io
    def io_parameters(self) -> list[tuple[str, nn.Parameter]]:
        candidates: list[nn.Parameter] = [
            self.backbone.embed_tokens.weight,
            *self.backbone.embed_tokens.embed_norm.parameters(),
            self.head.weight,
            *self.backbone.norm.parameters(),
            *self.backbone.final_input.parameters(),
        ]
        if hasattr(self.backbone, "message_input") and self.loop_passes > 1:
            candidates.extend(self.backbone.message_input.parameters())
        out: list[tuple[str, nn.Parameter]] = []
        seen: set[int] = set()
        for parameter in candidates:
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            out.append((self._names[id(parameter)], parameter))
        return out

    def make_replica(self, device: torch.device, dtype: torch.dtype) -> Replica:
        with torch.no_grad():
            embedding = self.backbone.embed_tokens.weight.detach().to(device=device, dtype=dtype, copy=True)
            head_weight = self.head.weight.detach().to(device=device, dtype=dtype, copy=True)
        embed_norm = _detached_copy(self.backbone.embed_tokens.embed_norm).to(device=device, dtype=dtype)
        norm = _detached_copy(self.backbone.norm).to(device=device, dtype=dtype)
        # BlockAttentionResidual / MessageAttentionResidual queries stay FP32 (as in _keep_in_fp32_modules_strict).
        final_input = _detached_copy(self.backbone.final_input).to(device=device)
        modules: dict[str, nn.Module] = {
            "embed_norm": embed_norm,
            "norm": norm,
            "final_input": final_input,
        }
        trainable: dict[str, nn.Parameter] = {}
        for mod_orig, mod_copy in (
            (self.backbone.embed_tokens.embed_norm, embed_norm),
            (self.backbone.norm, norm),
            (self.backbone.final_input, final_input),
        ):
            for (orig_p, (_, copy_p)) in zip(
                mod_orig.parameters(), mod_copy.named_parameters(), strict=True
            ):
                copy_p.requires_grad_(True)
                trainable[self._names[id(orig_p)]] = copy_p
        if hasattr(self.backbone, "message_input") and self.loop_passes > 1:
            msg_input = _detached_copy(self.backbone.message_input).to(device=device)
            modules["message_input"] = msg_input
            for orig_p, (_, copy_p) in zip(
                self.backbone.message_input.parameters(), msg_input.named_parameters(), strict=True
            ):
                copy_p.requires_grad_(True)
                trainable[self._names[id(orig_p)]] = copy_p
        return Replica(
            device=device,
            embedding=embedding,
            head_weight=head_weight,
            modules=modules,
            trainable=trainable,
        )

    # -------------------------------------------------------------- compute
    def embed(self, replica: Replica, input_ids: torch.Tensor) -> torch.Tensor:
        raw = F.embedding(input_ids, replica.embedding)
        return replica.modules["embed_norm"](raw)

    def embed_backward(
        self,
        replica: Replica,
        input_ids: torch.Tensor,
        upstream: tuple[torch.Tensor | None, ...],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        up0 = upstream[0]
        if up0 is None:
            raise RuntimeError("step 0 produced no gradient for the embedding output")
        embed_norm = replica.modules["embed_norm"]
        norm_items = [
            (name, param)
            for name, param in replica.trainable.items()
            if any(param is p for p in embed_norm.parameters())
        ]
        norm_params = tuple(p for _, p in norm_items)
        with torch.enable_grad():
            raw = F.embedding(input_ids, replica.embedding).detach().requires_grad_(True)
            out = embed_norm(raw)
        grads = torch.autograd.grad(
            out, (raw, *norm_params), grad_outputs=up0.to(out.dtype), allow_unused=True
        )
        raw_grad = grads[0].detach()
        extra = {
            name: g.float().detach()
            for (name, _), g in zip(norm_items, grads[1:], strict=True)
            if g is not None
        }
        return raw_grad, extra

    def initial_state(self, replica: Replica, hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
        empty_blocks = hidden.new_zeros(*hidden.shape[:-1], 0, hidden.shape[-1])
        return (hidden, empty_blocks)

    def anchor_numel(self, input_ids: torch.Tensor) -> int:
        """Exact element count saved across all logical steps for one chunk."""
        base = math.prod(input_ids.shape) * int(self.config.hidden_size)
        pre_blocks = self.loop_start // self.block_size
        loop_blocks = (self.loop_end - self.loop_start) // self.block_size
        total_mult = 0
        cur_blocks = 0
        for step in self._schedule:
            layer_idx = step.layer
            pass_idx = step.pass_index
            in_loop = self.loop_start <= layer_idx < self.loop_end
            if not in_loop:
                total_mult += 1 + cur_blocks
            elif pass_idx == 0:
                if self.loop_passes > 1:
                    total_mult += 1 + cur_blocks + 1 + pre_blocks
                else:
                    total_mult += 1 + cur_blocks
            else:
                is_last_pass = pass_idx == self.loop_passes - 1
                prev_b = max(0, loop_blocks - 1)
                if is_last_pass:
                    total_mult += 1 + cur_blocks + 1 + prev_b
                else:
                    total_mult += 1 + cur_blocks + 1 + pre_blocks + 1 + prev_b
            if layer_idx % self.block_size == 0:
                cur_blocks += 1
            if in_loop and layer_idx == self.loop_end - 1 and pass_idx < self.loop_passes - 1:
                cur_blocks = pre_blocks
        # Add 1x safety margin for alignment padding between tensors in HostArena
        return base * (total_mult + 1)

    def chunk_context(
        self,
        replica: Replica,
        input_ids: torch.Tensor,
        hidden: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> ChunkContext:
        is_packed = position_ids is not None
        if position_ids is None:
            position_ids = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
            seq_idx = None
        else:
            position_ids = position_ids.to(device=hidden.device)
            seq_idx = _doc_ids_from_position_ids(position_ids)
        if self._flash_enabled and hidden.is_cuda and hidden.dtype == torch.bfloat16:
            # Fused Triton FlashAttention computes causal/sliding masks and relative distances
            # directly in SRAM -> zero O(S^2) mask allocation even at 32K+ context!
            q_len = hidden.shape[1]
            rel_zero = torch.zeros((), dtype=torch.long, device=hidden.device).expand(q_len, q_len)
            empty = {"attention_mask": None, "relative_distance": rel_zero}
            kwargs: dict[str, Any] = {"conv_mask": None, "cache": None, "position_ids": position_ids}
            if seq_idx is not None:
                kwargs["seq_idx"] = seq_idx
            return ChunkContext(
                input_ids=input_ids,
                kwargs=kwargs,
                per_layer_type={"full_attention": empty, "sliding_attention": empty},
            )
        mod = sys.modules[type(self.backbone).__module__]
        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": hidden,
            "attention_mask": None,
            "cache": None,
            "position_ids": position_ids,
        }
        causal_masks = {
            "full_attention": mod.create_causal_mask(**mask_kwargs),
            "sliding_attention": mod.create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": mod.create_recurrent_attention_mask(**mask_kwargs),
        }
        if is_packed:
            assert seq_idx is not None
            s = hidden.shape[1]
            idx = torch.arange(s, device=hidden.device)
            raw_dist = idx[:, None] - idx[None, :]
            same_doc = seq_idx[:, None, :, None] == seq_idx[:, None, None, :]
            packed_rel = torch.where(same_doc, raw_dist.unsqueeze(0).unsqueeze(0), -1)
            rel_dists = {"full_attention": packed_rel, "sliding_attention": packed_rel}
        else:
            rel_dists = {
                "full_attention": mod.get_relative_distance(hidden, None, is_sliding=False),
                "sliding_attention": mod.get_relative_distance(hidden, None, is_sliding=True),
            }
        per_type = {
            "full_attention": {
                "attention_mask": causal_masks["full_attention"],
                "relative_distance": rel_dists["full_attention"],
            },
            "sliding_attention": {
                "attention_mask": causal_masks["sliding_attention"],
                "relative_distance": rel_dists["sliding_attention"],
            },
        }
        kwargs = {
            "conv_mask": causal_masks["linear_attention"],
            "cache": None,
            "position_ids": position_ids,
        }
        if seq_idx is not None:
            kwargs["seq_idx"] = seq_idx
        return ChunkContext(input_ids=input_ids, kwargs=kwargs, per_layer_type=per_type)

    def step_replica_params(
        self, step: ScheduleStep, replica: Replica
    ) -> list[tuple[str, nn.Parameter]]:
        if step.pass_index <= 0 or "message_input" not in replica.modules:
            return []
        msg_mod = replica.modules["message_input"]
        return [
            (name, param)
            for name, param in replica.trainable.items()
            if any(param is p for p in msg_mod.parameters())
        ]

    def step_forward(
        self,
        step: ScheduleStep,
        module: nn.Module,
        state: tuple[torch.Tensor, ...],
        context: ChunkContext,
        carry: Any,
        replica: Replica,
    ) -> tuple[tuple[torch.Tensor, ...], Any]:
        layer_idx = step.layer
        pass_idx = step.pass_index
        in_loop = self.loop_start <= layer_idx < self.loop_end
        kwargs = dict(context.kwargs)
        kwargs.update(context.per_layer_type[module.attention_type])

        if not in_loop:
            hidden, block_states = state
            new_hidden = module(hidden, block_states, **kwargs)
            if module.is_block_boundary:
                block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
            # Transition right before entering loop pass 0: preserve pre-loop state
            if layer_idx == self.loop_start - 1 and self.loop_passes > 1:
                return (new_hidden, block_states, new_hidden, block_states), None
            return (new_hidden, block_states), None

        # Inside looped core [loop_start, loop_end)
        if pass_idx == 0:
            if self.loop_passes > 1:
                hidden, block_states, pre_hidden, pre_blocks = state
            else:
                hidden, block_states = state
                pre_hidden = pre_blocks = None
            new_hidden = module(hidden, block_states, messages=None, **kwargs)
            if module.is_block_boundary:
                block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
            if layer_idx < self.loop_end - 1:
                if self.loop_passes > 1:
                    return (new_hidden, block_states, pre_hidden, pre_blocks), None
                return (new_hidden, block_states), None
            # End of pass 0
            if self.loop_passes == 1:
                return (new_hidden, block_states), None
            assert pre_hidden is not None and pre_blocks is not None
            num_pre = pre_blocks.shape[-2]
            prev_blocks = block_states[..., num_pre + 1 :, :]
            prev_hidden = new_hidden
            if self.loop_passes == 2:
                # Next pass (pass 1) is the final pass; no need to carry pre_loop further
                return (pre_hidden, pre_blocks, prev_hidden, prev_blocks), None
            return (pre_hidden, pre_blocks, pre_hidden, pre_blocks, prev_hidden, prev_blocks), None

        # Loop pass >= 1 (receives cross-loop messages from previous pass)
        is_last_pass = pass_idx == self.loop_passes - 1
        if is_last_pass:
            hidden, block_states, prev_hidden, prev_blocks = state
            pre_hidden = pre_blocks = None
        else:
            hidden, block_states, pre_hidden, pre_blocks, prev_hidden, prev_blocks = state

        messages = replica.modules["message_input"](prev_blocks, prev_hidden, step.loop_layer_index)
        new_hidden = module(hidden, block_states, messages=messages, **kwargs)
        if module.is_block_boundary:
            block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)

        if layer_idx < self.loop_end - 1:
            if is_last_pass:
                return (new_hidden, block_states, prev_hidden, prev_blocks), None
            return (new_hidden, block_states, pre_hidden, pre_blocks, prev_hidden, prev_blocks), None

        # End of pass >= 1
        if is_last_pass:
            return (new_hidden, block_states), None
        assert pre_hidden is not None and pre_blocks is not None
        num_pre = pre_blocks.shape[-2]
        next_prev_blocks = block_states[..., num_pre + 1 :, :]
        next_prev_hidden = new_hidden
        if pass_idx + 1 == self.loop_passes - 1:
            return (pre_hidden, pre_blocks, next_prev_hidden, next_prev_blocks), None
        return (
            pre_hidden,
            pre_blocks,
            pre_hidden,
            pre_blocks,
            next_prev_hidden,
            next_prev_blocks,
        ), None

    def final_hidden(self, replica: Replica, hidden: torch.Tensor) -> torch.Tensor:
        return replica.modules["norm"](hidden)

    def final_hidden_from_state(
        self, replica: Replica, state: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        hidden, block_states = state
        out = replica.modules["final_input"](block_states, hidden)[0]
        return replica.modules["norm"](out).to(hidden.dtype)

    @torch.no_grad()
    def mixed_exit_loop_layer(
        self,
        layer_idx: int,
        loop_layer_index: int,
        pass_idx: int,
        module: nn.Module,
        hidden: torch.Tensor,
        block_states: torch.Tensor,
        prev_hidden: torch.Tensor | None,
        prev_blocks: torch.Tensor | None,
        exited_mask: torch.Tensor | None,
        frozen_hidden: torch.Tensor | None,
        frozen_blocks: torch.Tensor | None,
        context: ChunkContext,
        replica: Replica,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute one looped decoder layer with per-token early exit.

        Tokens with ``exited_mask[b, s] == True`` carry their frozen pass-k state
        ``(frozen_hidden, frozen_blocks)`` forward unchanged so later-pass active
        tokens can still attend to them, while exited tokens' own states are never
        overwritten.
        """
        kwargs = dict(context.kwargs)
        kwargs.update(context.per_layer_type[module.attention_type])

        if exited_mask is not None and exited_mask.any():
            assert frozen_hidden is not None and frozen_blocks is not None
            mask_h = exited_mask.unsqueeze(-1)  # [B, S, 1]
            # Present frozen pass-k state into attention K/V for exited tokens
            cur_h = torch.where(mask_h, frozen_hidden, hidden)
            cur_b_len = block_states.shape[-2]
            cur_b = torch.where(mask_h.unsqueeze(-2), frozen_blocks[..., :cur_b_len, :], block_states)
        else:
            cur_h = hidden
            cur_b = block_states

        if pass_idx == 0:
            new_h = module(cur_h, cur_b, messages=None, **kwargs)
        else:
            assert prev_hidden is not None and prev_blocks is not None
            messages = replica.modules["message_input"](prev_blocks, prev_hidden, loop_layer_index)
            new_h = module(cur_h, cur_b, messages=messages, **kwargs)

        if exited_mask is not None and exited_mask.any():
            assert frozen_hidden is not None and frozen_blocks is not None
            mask_h = exited_mask.unsqueeze(-1)
            new_h = torch.where(mask_h, frozen_hidden, new_h)
            if module.is_block_boundary:
                next_b = torch.cat([cur_b, cur_h.unsqueeze(-2)], dim=-2)
                nb_len = next_b.shape[-2]
                next_b = torch.where(mask_h.unsqueeze(-2), frozen_blocks[..., :nb_len, :], next_b)
            else:
                next_b = cur_b
            return new_h, next_b

        if module.is_block_boundary:
            cur_b = torch.cat([cur_b, cur_h.unsqueeze(-2)], dim=-2)
        return new_h, cur_b

    def on_engine_start(self, engine: Any) -> None:
        if not getattr(engine.options, "fast_kernels", True):
            _install_packed_short_conv()
            return
        if engine.is_cuda and engine.options.compute_dtype == torch.bfloat16:
            # Prefer Halo's full M3 Triton kernel stack (SM90 FlashAttention, SoftcappedSwiGLU,
            # Block/Message AttentionResidual, MoE gather/combine, short-conv, RMSNorm, L2Clip).
            try:
                from halo.models.attention.inkling2_relative_flex import (
                    INKLING2_RELATIVE_FLEX,
                    register_inkling2_relative_flex,
                )
                from halo.models.families.inkling2 import apply_inkling2_patches

                register_inkling2_relative_flex()
                apply_inkling2_patches()
                self._config._attn_implementation = INKLING2_RELATIVE_FLEX
                if hasattr(self.model, "config"):
                    self.model.config._attn_implementation = INKLING2_RELATIVE_FLEX
                self._halo_triton_enabled = True
                # Slots deep-copy `config` during build_slot, so update every submodule's config and
                # mark RelativePositionBias to emit compact [B, H, Q, R] logits on all existing slots.
                for dev_slots in getattr(engine, "slots", ()):
                    for slot in dev_slots:
                        for mod in getattr(slot, "modules", {}).values():
                            for sub in mod.modules():
                                cfg = getattr(sub, "config", None)
                                if cfg is not None:
                                    cfg._attn_implementation = INKLING2_RELATIVE_FLEX
                            attn = getattr(mod, "self_attn", None)
                            rpb = getattr(attn, "relative_position_bias", None)
                            if rpb is not None:
                                rpb.emits_compact_logits = True
                self._flash_enabled = True
                engine.inkling_flash_attn = True
                engine.grouped_mm = "halo_inkling2_triton"
                return
            except Exception:  # noqa: BLE001
                pass
            _install_packed_short_conv()
            if _install_flash_attention(engine.devices[0]):
                self._flash_enabled = True
                engine.inkling_flash_attn = True
            if _install_grouped_mm_experts(engine.devices[0]):
                engine.grouped_mm = "inkling_grouped_mm"
            return
        _install_packed_short_conv()


def _doc_ids_from_position_ids(position_ids: torch.Tensor) -> torch.Tensor:
    """Map resetting per-example ``position_ids`` ``[B, S]`` to contiguous doc IDs ``[B, S]``."""
    is_new = torch.zeros_like(position_ids, dtype=torch.bool)
    if position_ids.shape[1] > 1:
        is_new[:, 1:] = position_ids[:, 1:] != (position_ids[:, :-1] + 1)
    return is_new.cumsum(dim=-1, dtype=torch.int32)


def _causal_conv1d_with_seq_idx(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    seq_idx: torch.Tensor,
) -> torch.Tensor:
    """Exact per-document causal depthwise conv1d respecting ``seq_idx`` ``[B, S]``."""
    _, channels, _ = hidden_states.shape
    k = weight.shape[-1]
    x = hidden_states.to(weight.dtype)
    x_pad = F.pad(x, (k - 1, 0))
    windows = x_pad.unfold(-1, k, 1)  # [B, C, S, K]
    seq_d = seq_idx.to(hidden_states.device)
    seq_pad = F.pad(seq_d, (k - 1, 0), value=-1)
    win_seq = seq_pad.unfold(-1, k, 1)  # [B, S, K]
    valid = (win_seq == seq_d.unsqueeze(-1)).unsqueeze(1)  # [B, 1, S, K]
    out = (windows * valid.to(windows.dtype) * weight.view(1, channels, 1, k)).sum(dim=-1)
    if bias is not None:
        out = out + bias.view(1, channels, 1)
    return out.to(hidden_states.dtype)


def _packed_short_conv_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    dynamic_input: torch.Tensor | None = None,
    cache: Any = None,
    conv_mask: torch.Tensor | None = None,
    cache_offset: int = 0,
    **kwargs: Any,
) -> torch.Tensor:
    seq_idx = kwargs.get("seq_idx")
    if seq_idx is None or cache is not None:
        return self._fuse_orig_sconv_forward(
            hidden_states,
            dynamic_input=dynamic_input,
            cache=cache,
            conv_mask=conv_mask,
            cache_offset=cache_offset,
            **kwargs,
        )
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.float()
    residual = hidden_states
    if conv_mask is not None:
        hidden_states = (hidden_states * conv_mask[:, :, None]).to(hidden_states.dtype)
    hidden_states = hidden_states.transpose(1, 2)
    hidden_states = _causal_conv1d_with_seq_idx(
        hidden_states, self.conv1d.weight.squeeze(1), self.conv1d.bias, seq_idx
    )
    hidden_states = hidden_states.transpose(1, 2)
    hidden_states = (hidden_states + residual) / math.sqrt(self.conv_kernel_size + 1)
    return hidden_states.to(dtype=input_dtype)


def _install_packed_short_conv() -> bool:
    """Patch ``Inkling2LoopShortConvolution`` so ``seq_idx`` blocks cross-doc conv leakage."""
    try:
        from transformers.models.inkling2_loop.modeling_inkling2_loop import (
            Inkling2LoopShortConvolution,
        )
    except Exception:  # noqa: BLE001
        return False
    if getattr(Inkling2LoopShortConvolution, "_fuse_packed_sconv_patched", False):
        return True
    Inkling2LoopShortConvolution._fuse_orig_sconv_forward = Inkling2LoopShortConvolution.forward
    Inkling2LoopShortConvolution.forward = _packed_short_conv_forward
    Inkling2LoopShortConvolution._fuse_packed_sconv_patched = True
    return True


def _compute_rel_logits(rpb: nn.Module, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    relative_states = rpb.linear(hidden_states).view(*hidden_states.shape[:-1], rpb.num_heads, -1)
    relative_states = rpb.norm(relative_states, position_ids)
    return (relative_states @ rpb.proj).transpose(1, 2)


def _fast_sliding_attn_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor,
    conv_mask: torch.Tensor | None = None,
    cache: Any = None,
    key_hidden_states: torch.Tensor | None = None,
    value_hidden_states: torch.Tensor | None = None,
    cache_offset: int = 0,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if (
        cache is not None
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or (self.training and self.attention_dropout > 0.0)
        or self.head_dim not in (64, 128)
    ):
        return self._fuse_orig_attn_forward(
            hidden_states, attention_mask, relative_distance, conv_mask, cache,
            key_hidden_states, value_hidden_states, cache_offset, **kwargs,
        )
    from .inkling2_kernels import inkling_flash_attention

    key_hidden_states = hidden_states if key_hidden_states is None else key_hidden_states
    value_hidden_states = hidden_states if value_hidden_states is None else value_hidden_states
    input_shape = hidden_states.shape[:-1]
    pos_ids = kwargs["position_ids"]

    q = self.q_proj(hidden_states, pos_ids)
    k = self.k_proj(key_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
    v = self.v_proj(value_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
    rel_logits = _compute_rel_logits(self.relative_position_bias, hidden_states, pos_ids)
    sinks = self.sink_proj(hidden_states).transpose(1, 2)

    attn_output = inkling_flash_attention(
        q, k, v, rel_logits, sinks, float(self.scaling), int(self.sliding_window or 0),
        doc_ids=kwargs.get("seq_idx"),
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output, hidden_states)
    return attn_output, None


def _fast_full_attn_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    key_hidden_states: torch.Tensor,
    value_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor,
    conv_mask: torch.Tensor | None = None,
    cache: Any = None,
    cache_offset: int = 0,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if (
        cache is not None
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or (self.training and self.attention_dropout > 0.0)
        or self.head_dim not in (64, 128)
    ):
        return self._fuse_orig_attn_forward(
            hidden_states, key_hidden_states, value_hidden_states, attention_mask,
            relative_distance, conv_mask, cache, cache_offset, **kwargs,
        )
    from .inkling2_kernels import inkling_flash_attention

    input_shape = hidden_states.shape[:-1]
    pos_ids = kwargs["position_ids"]

    q = self.q_proj(hidden_states, pos_ids)
    k = self.k_proj(key_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
    v = self.v_proj(value_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
    rel_logits = _compute_rel_logits(self.relative_position_bias, hidden_states, pos_ids)
    sinks = self.sink_proj(hidden_states).transpose(1, 2)

    attn_output = inkling_flash_attention(
        q, k, v, rel_logits, sinks, float(self.scaling), int(self.sliding_window or 0),
        doc_ids=kwargs.get("seq_idx"),
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output, hidden_states)
    return attn_output, None


def _install_flash_attention(device: torch.device) -> bool:
    try:
        from transformers.models.inkling2_loop.modeling_inkling2_loop import (
            Inkling2LoopFullAttention,
            Inkling2LoopSlidingAttention,
        )

        from .inkling2_kernels import inkling_flash_attention
    except Exception:  # noqa: BLE001
        return False
    if getattr(Inkling2LoopSlidingAttention, "_fuse_flash_patched", False):
        return True
    try:
        with torch.cuda.device(device):
            q = torch.randn(1, 6, 128, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(1, 2, 128, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(1, 2, 128, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
            rel = torch.randn(1, 6, 128, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
            sinks = torch.randn(1, 6, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
            out = inkling_flash_attention(q, k, v, rel, sinks, 128**-0.5, 64)
            out.backward(torch.randn_like(out))
            torch.cuda.synchronize(device)
    except Exception:  # noqa: BLE001
        return False
    Inkling2LoopSlidingAttention._fuse_orig_attn_forward = Inkling2LoopSlidingAttention.forward
    Inkling2LoopSlidingAttention.forward = _fast_sliding_attn_forward
    Inkling2LoopSlidingAttention._fuse_flash_patched = True
    Inkling2LoopFullAttention._fuse_orig_attn_forward = Inkling2LoopFullAttention.forward
    Inkling2LoopFullAttention.forward = _fast_full_attn_forward
    Inkling2LoopFullAttention._fuse_flash_patched = True
    return True


def _grouped_mm_experts_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Vectorized Blackwell/Hopper ``torch._grouped_mm`` replacement for the 128-expert Python loop."""
    if not hidden_states.is_cuda or hidden_states.dtype != torch.bfloat16 or self.gate_up_proj.dtype != torch.bfloat16:
        return self._fuse_orig_forward(hidden_states, top_k_index, top_k_weights)
    n_tok, hidden_dim = hidden_states.shape
    if n_tok == 0:
        return torch.zeros_like(hidden_states)
    top_k = top_k_index.shape[1]
    num_experts = self.num_experts
    flat_exp = top_k_index.reshape(-1)
    flat_w = top_k_weights.reshape(-1)

    order = torch.argsort(flat_exp, stable=False)
    sorted_exp = flat_exp.index_select(0, order)
    tok_idx = torch.div(order, top_k, rounding_mode="floor")
    counts = torch.bincount(sorted_exp, minlength=num_experts)
    offs = counts.cumsum(0, dtype=torch.int32)

    x_sorted = hidden_states.index_select(0, tok_idx)
    gate_up = torch._grouped_mm(x_sorted, self.gate_up_proj.transpose(-2, -1), offs=offs)
    act = self._apply_gate(gate_up)
    out_sorted = torch._grouped_mm(act, self.down_proj.transpose(-2, -1), offs=offs)

    weighted = out_sorted.float() * flat_w.index_select(0, order).unsqueeze(-1)
    final = torch.zeros((n_tok, hidden_dim), dtype=torch.float32, device=hidden_states.device)
    final.index_add_(0, tok_idx, weighted)
    return final.to(hidden_states.dtype)


def _install_grouped_mm_experts(device: torch.device) -> bool:
    """Probe ``torch._grouped_mm`` (forward + backward) and patch ``Inkling2LoopExperts`` if exact."""
    if not hasattr(torch, "_grouped_mm"):
        return False
    try:
        from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts
    except Exception:  # noqa: BLE001
        return False
    if getattr(Inkling2LoopExperts, "_fuse_grouped_mm_patched", False):
        return True
    try:
        with torch.cuda.device(device):
            x = torch.randn(32, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
            w = torch.randn(4, 128, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
            offs = torch.tensor([8, 16, 24, 32], device=device, dtype=torch.int32)
            y = torch._grouped_mm(x, w.transpose(-2, -1), offs=offs)
            y.backward(torch.randn_like(y))
            torch.cuda.synchronize(device)
    except Exception:  # noqa: BLE001
        return False
    Inkling2LoopExperts._fuse_orig_forward = Inkling2LoopExperts.forward
    Inkling2LoopExperts.forward = _grouped_mm_experts_forward
    Inkling2LoopExperts._fuse_grouped_mm_patched = True
    return True
