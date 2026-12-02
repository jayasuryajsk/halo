"""GLM-5.3-Flash (``glm5_next``).

What differs from a plain decoder:

* **Hyper-connection streams.** The residual is ``hc_mult`` parallel streams:
  the embedding is copied into every stream, layers mix them, and the final
  head averages them (``hc_head``) before the norm. Layer inputs are therefore
  ``[batch, seq, hc_mult, hidden]``, and the embedding gradient is the sum over
  streams.
* **Top-k carry.** Indexed-attention layers return the DSA top-k selection,
  which "shared" indexer layers reuse. It is threaded through as the carry and
  saved per layer for the replay.
* **NoPE and recurrent masks.** No rotary embeddings; one boolean mask shared
  by linear (KDA) and indexed attention layers.
* **Kernels.** KDA layers use flash-linear-attention Triton kernels. Triton's
  autotuner keeps per-launch state on the shared kernel object, so concurrent
  launches from the per-GPU threads race; we serialise ``Autotuner.run``.
"""

from __future__ import annotations

import sys
import threading
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .base import ChunkContext, Replica
from .hf_decoder import HFDecoderAdapter, _detached_copy


class Glm5NextAdapter(HFDecoderAdapter):
    name = "glm5-next"
    model_types = ("glm5_next", "glm5_next_text")
    uses_rotary = False
    #: KDA layers would carry recurrent state across packed examples.
    supports_packing = False

    @property
    def streams(self) -> int:
        return int(self.config.hc_mult)

    def make_replica(self, device: torch.device, dtype: torch.dtype) -> Replica:
        replica = super().make_replica(device, dtype)
        replica.modules["hc_head"] = _detached_copy(self.backbone.hc_head).to(device=device)
        return replica

    def anchor_shape(self, input_ids: torch.Tensor) -> tuple[int, ...]:
        return (*input_ids.shape, self.streams, self.config.hidden_size)

    def embed(self, replica: Replica, input_ids: torch.Tensor) -> torch.Tensor:
        embeds = F.embedding(input_ids, replica.embedding)
        return embeds.unsqueeze(2).expand(-1, -1, self.streams, -1).contiguous()

    def embedding_grad(self, upstream: torch.Tensor) -> torch.Tensor:
        return upstream.sum(dim=2)

    def chunk_context(self, replica: Replica, input_ids: torch.Tensor, hidden: torch.Tensor,
                      position_ids: torch.Tensor | None = None) -> ChunkContext:
        if position_ids is not None:  # KDA layers would carry state across examples
            raise NotImplementedError("GLM-5 Next does not support packed sequences")
        module = sys.modules[type(self.backbone).__module__]
        embeds = hidden[:, :, 0]
        mask = module.create_recurrent_attention_mask(config=self.config, inputs_embeds=embeds,
                                                      attention_mask=None, past_key_values=None)
        if mask is None:
            mask = torch.ones(embeds.shape[:2], dtype=torch.bool, device=embeds.device)
        mask = mask.bool()
        position_ids = torch.arange(embeds.shape[1], device=embeds.device).unsqueeze(0)
        kwargs = {"attention_mask": mask, "position_ids": position_ids,
                  "position_embeddings": None, "input_ids": input_ids,
                  "past_key_values": None}
        return ChunkContext(input_ids=input_ids, kwargs=kwargs)

    def layer_forward(self, index: int, module: nn.Module, hidden: torch.Tensor,
                      context: ChunkContext, carry: Any) -> tuple[torch.Tensor, Any]:
        # Mirrors Glm5NextTextModel.forward: each layer receives exactly what
        # the previous layer returned as its top-k (None after KDA layers).
        out = module(hidden, prev_topk_indices=carry, **context.kwargs)
        if isinstance(out, tuple):
            return out[0], (out[1] if len(out) > 1 else None)
        return out, None

    def final_hidden(self, replica: Replica, hidden: torch.Tensor) -> torch.Tensor:
        return replica.modules["norm"](replica.modules["hc_head"](hidden))

    def on_engine_start(self, engine: Any) -> None:
        if engine.is_cuda and engine.n > 1:
            serialise_triton_autotuners()


_AUTOTUNE_LOCK = threading.RLock()


def serialise_triton_autotuners() -> None:
    """Wrap ``Autotuner.run`` (and subclasses) in one process-wide lock."""
    import importlib

    for name in ("fla.ops.utils.cache", "fla.ops.kda", "fla.modules.norm.l2norm"):
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001 - optional kernels
            pass
    try:
        from triton.runtime.autotuner import Autotuner
    except Exception:  # noqa: BLE001
        return
    todo = [Autotuner]
    while todo:
        cls = todo.pop()
        todo.extend(cls.__subclasses__())
        if "_fuse_locked" in cls.__dict__ or "run" not in cls.__dict__:
            continue
        original = cls.__dict__["run"]

        def run(self, *args, _original=original, **kwargs):
            with _AUTOTUNE_LOCK:
                return _original(self, *args, **kwargs)

        cls.run = run
        cls._fuse_locked = True
