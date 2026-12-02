"""Adapter for standard Hugging Face decoder-only language models.

Covers the common layout ``model.model.{embed_tokens, layers, norm, rotary_emb}``
plus ``model.lm_head`` with decoder layers called as
``layer(hidden, attention_mask=..., position_ids=..., position_embeddings=...)``.
That includes Llama, Mistral, Qwen2, Qwen3 and Qwen3-MoE (stacked 3-D experts).

Architectures that scale the embedding, pass state between layers or need
special masks get their own subclass.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .base import ChunkContext, ModelAdapter, Replica


def _text_backbone(model: nn.Module) -> nn.Module:
    outer = getattr(model, "model", None)
    if outer is None:
        raise TypeError(f"{type(model).__name__} has no .model backbone")
    backbone = getattr(outer, "language_model", outer)
    missing = [name for name in ("embed_tokens", "layers", "norm") if not hasattr(backbone, name)]
    if missing:
        raise TypeError(f"could not find the decoder backbone; missing {', '.join(missing)}")
    return backbone


def _detached_copy(module: nn.Module) -> nn.Module:
    """Deep copy without accelerate's device-placement hooks, which would move
    every input back to the original module's GPU (``device_map="auto"``)."""
    clone = copy.deepcopy(module)
    try:
        from accelerate.hooks import remove_hook_from_module
    except ImportError:  # pragma: no cover - accelerate is optional
        return clone
    return remove_hook_from_module(clone, recurse=True)


class HFDecoderAdapter(ModelAdapter):
    name = "hf-decoder"
    model_types = ("llama", "mistral", "qwen2", "qwen3", "qwen3_moe")
    supports_packing = True
    #: Whether layers take rotary ``position_embeddings`` from the backbone.
    uses_rotary = True

    #: Layer types handled with a sliding-window mask.
    sliding_types = ("sliding_attention",)

    def __init__(self, model: nn.Module) -> None:
        super().__init__(model)
        self.backbone = _text_backbone(model)
        head = getattr(model, "lm_head", None)
        if head is None:
            raise TypeError(f"{type(model).__name__} has no lm_head")
        self.head = head
        self._config = getattr(model.config, "text_config", model.config)
        self._config.use_cache = False
        # First name wins, so a tied head maps to the embedding's name.
        self._names: dict[int, str] = {}
        for name, parameter in model.named_parameters(remove_duplicate=False):
            self._names.setdefault(id(parameter), name)
        self._layers_path = self._find_layers_path(model)
        self.tied = self.head.weight is self.backbone.embed_tokens.weight

    @staticmethod
    def _find_layers_path(model: nn.Module) -> str:
        backbone = _text_backbone(model)
        for name, module in model.named_modules():
            if module is backbone.layers:
                return name
        raise TypeError("decoder layers are not reachable from the model root")

    # ------------------------------------------------------------ structure
    @property
    def config(self) -> Any:
        return self._config

    @property
    def layers(self) -> nn.ModuleList:
        return self.backbone.layers

    def layer_prefix(self, index: int) -> str:
        return f"{self._layers_path}.{index}."

    def new_layer(self, index: int) -> nn.Module:
        layer_class = type(self.layers[index])
        with torch.device("meta"):
            return layer_class(self.config, index)

    # ------------------------------------------------------------------ io
    def io_parameters(self) -> list[tuple[str, nn.Parameter]]:
        candidates: list[nn.Parameter] = [self.backbone.embed_tokens.weight, self.head.weight]
        candidates += list(self.backbone.norm.parameters())
        out: list[tuple[str, nn.Parameter]] = []
        seen: set[int] = set()
        for parameter in candidates:
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            out.append((self._names[id(parameter)], parameter))
        return out

    def embedding_parameter(self) -> nn.Parameter:
        return self.backbone.embed_tokens.weight

    def head_parameter(self) -> nn.Parameter:
        return self.head.weight

    def embedding_padding_idx(self) -> int | None:
        return getattr(self.backbone.embed_tokens, "padding_idx", None)

    def make_replica(self, device: torch.device, dtype: torch.dtype) -> Replica:
        with torch.no_grad():
            embedding = self.backbone.embed_tokens.weight.detach().to(device=device, dtype=dtype, copy=True)
            if self.tied:
                head_weight = embedding
            else:
                head_weight = self.head.weight.detach().to(device=device, dtype=dtype, copy=True)
        norm = _detached_copy(self.backbone.norm).to(device=device, dtype=dtype)
        modules: dict[str, nn.Module] = {"norm": norm}
        rotary = getattr(self.backbone, "rotary_emb", None)
        if rotary is not None and self.uses_rotary:
            modules["rotary"] = _detached_copy(rotary).to(device=device)
        trainable = {}
        norm_prefix = self._names[id(next(self.backbone.norm.parameters()))].rsplit(".", 1)[0]
        for local_name, parameter in norm.named_parameters():
            parameter.requires_grad_(True)
            trainable[f"{norm_prefix}.{local_name}"] = parameter
        return Replica(device=device, embedding=embedding, head_weight=head_weight,
                       modules=modules, trainable=trainable)

    def replica_targets(self, replica: Replica, io_name: str) -> list[torch.Tensor]:
        embed_name = self._names[id(self.backbone.embed_tokens.weight)]
        head_name = self._names[id(self.head.weight)]
        if io_name == embed_name:
            return [replica.embedding]  # the tied head shares this tensor
        if io_name == head_name:
            return [replica.head_weight]
        if io_name in replica.trainable:
            return [replica.trainable[io_name].data]
        raise KeyError(f"unknown IO parameter {io_name}")

    # -------------------------------------------------------------- compute
    def embed(self, replica: Replica, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, replica.embedding)

    def chunk_context(self, replica: Replica, input_ids: torch.Tensor, hidden: torch.Tensor,
                      position_ids: torch.Tensor | None = None) -> ChunkContext:
        from transformers.masking_utils import (
            create_causal_mask,
            create_sliding_window_causal_mask,
        )

        # With attention_mask=None, transformers reads example boundaries off
        # position_ids (a step other than +1) and makes the mask block-diagonal.
        if position_ids is None:
            position_ids = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
        rotary = replica.modules.get("rotary")
        position_embeddings = rotary(hidden, position_ids) if rotary is not None else None
        mask_kwargs = dict(config=self.config, inputs_embeds=hidden, attention_mask=None,
                           past_key_values=None, position_ids=position_ids)
        per_type: dict[str, dict[str, Any]] = {}
        layer_types = getattr(self.config, "layer_types", None) or ["full_attention"]
        for layer_type in set(layer_types):
            if layer_type in self.sliding_types:
                mask = create_sliding_window_causal_mask(**mask_kwargs)
            else:
                mask = create_causal_mask(**mask_kwargs)
            per_type[layer_type] = {"attention_mask": mask}
        kwargs = {"position_ids": position_ids, "position_embeddings": position_embeddings,
                  "past_key_values": None, "use_cache": False}
        return ChunkContext(input_ids=input_ids, kwargs=kwargs, per_layer_type=per_type)

    def _layer_type(self, index: int) -> str:
        layer_types = getattr(self.config, "layer_types", None)
        return layer_types[index] if layer_types else "full_attention"

    def layer_forward(self, index: int, module: nn.Module, hidden: torch.Tensor,
                      context: ChunkContext, carry: Any) -> tuple[torch.Tensor, Any]:
        kwargs = dict(context.kwargs)
        kwargs.update(context.per_layer_type[self._layer_type(index)])
        out = module(hidden, **kwargs)
        if isinstance(out, tuple):
            out = out[0]
        return out, None

    def final_hidden(self, replica: Replica, hidden: torch.Tensor) -> torch.Tensor:
        return replica.modules["norm"](hidden)
