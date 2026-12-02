"""The model adapter contract.

FuSE never calls a model's top-level ``forward``. It drives the decoder one
layer at a time, so every architecture has to say how to:

* find its decoder layers, embedding, final norm and output head;
* build an empty copy of a layer (the GPU workspace the masters stream into);
* turn token ids into the first layer's input, and the last layer's output
  into normalised hidden states for the head;
* call one layer with the right keyword arguments, threading any per-layer
  state the architecture passes from one layer to the next.

Adding support for a new architecture means subclassing :class:`ModelAdapter`
(usually :class:`fuse.adapters.hf_decoder.HFDecoderAdapter`) and registering
it. See ``docs/ADDING_A_MODEL.md``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch
from torch import nn


@dataclass(frozen=True)
class ScheduleStep:
    """One logical decoder step in a forward pass.

    Ordinary decoders visit each physical layer once (``pass_index=0``).
    Looped transformers revisit a block of physical layers across multiple
    passes while sharing their weights.
    """

    layer: int
    pass_index: int = 0
    loop_layer_index: int = 0


@dataclass
class Replica:
    """Per-worker copies of the small modules used outside the decoder layers.

    ``trainable`` lists the replica parameters whose gradients FuSE collects
    (for example the final norm). Their master copies live in the engine.
    """

    device: torch.device
    embedding: torch.Tensor
    head_weight: torch.Tensor
    modules: dict[str, nn.Module] = field(default_factory=dict)
    trainable: dict[str, nn.Parameter] = field(default_factory=dict)


@dataclass
class ChunkContext:
    """Everything a layer call needs besides the hidden states.

    ``layer_kwargs(i)`` returns the keyword arguments for layer ``i``;
    adapters may keep per-layer-type masks or position embeddings in
    ``extras``.
    """

    input_ids: torch.Tensor
    kwargs: dict[str, Any]
    per_layer_type: dict[str, dict[str, Any]] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)


class ModelAdapter(ABC):
    """Architecture-specific glue between a Hugging Face model and the engine."""

    #: Short name used in configs and logs.
    name: ClassVar[str] = ""
    #: ``config.model_type`` values this adapter handles.
    model_types: ClassVar[tuple[str, ...]] = ()
    #: Whether ``chunk_context`` accepts per-example ``position_ids`` (packed rows).
    supports_packing: ClassVar[bool] = False

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    # ------------------------------------------------------------ structure
    @property
    @abstractmethod
    def config(self) -> Any:
        """The text (decoder) config."""

    @property
    @abstractmethod
    def layers(self) -> nn.ModuleList:
        """The decoder layers, in order."""

    @abstractmethod
    def layer_prefix(self, index: int) -> str:
        """State-dict prefix of layer ``index`` in the full model, e.g. ``model.layers.3.``."""

    def num_layers(self) -> int:
        return len(self.layers)

    def execution_schedule(self) -> list[ScheduleStep]:
        """Ordered logical steps executed by one forward pass.

        Defaults to visiting every physical layer once in order.
        """
        return [ScheduleStep(layer=i) for i in range(self.num_layers())]

    def logit_softcap(self) -> float | None:
        """Optional ``cap * tanh(logits / cap)`` applied after the output head."""
        return None

    def layer_signature(self, index: int) -> str:
        """Layers with equal signatures share one workspace module.

        A workspace built for one layer is reused for every layer with the same
        signature, so the signature must capture anything a layer fixes at
        construction time. The default combines

        * the layer's structure (class, state-dict names and shapes), and
        * every per-layer schedule in the config (any list as long as the
          layer count, e.g. ``layer_types``), at this index and the next one,
          because some layers behave differently depending on their neighbour
          (sliding versus full attention, shared versus owned indexers).
        """
        cache = self.__dict__.setdefault("_signature_cache", {})
        if index not in cache:
            template = self.new_layer(index)
            shapes = ",".join(f"{k}:{tuple(v.shape)}" for k, v in template.state_dict().items())
            parts = [type(template).__name__, f"{hash(shapes) & 0xFFFFFFFF:08x}"]
            n = self.num_layers()
            config = self.config
            for attribute in sorted(vars(config)):
                values = getattr(config, attribute)
                if isinstance(values, (list, tuple)) and len(values) == n and n > 1:
                    following = values[index + 1] if index + 1 < n else None
                    parts.append(f"{attribute}={values[index]}>{following}")
            cache[index] = "|".join(str(part) for part in parts)
        return cache[index]

    @abstractmethod
    def new_layer(self, index: int) -> nn.Module:
        """A freshly constructed, unquantised layer ``index`` on the meta device."""

    # ------------------------------------------------------------------ io
    @abstractmethod
    def io_parameters(self) -> list[tuple[str, nn.Parameter]]:
        """Trainable non-layer parameters as (full-model state-dict name, parameter).

        Tied parameters must appear once. The engine trains these when
        ``train_io`` is on.
        """

    @abstractmethod
    def embedding_parameter(self) -> nn.Parameter:
        """The input embedding matrix (one of :meth:`io_parameters`)."""

    @abstractmethod
    def head_parameter(self) -> nn.Parameter:
        """The output head matrix (the embedding itself when tied)."""

    def embedding_padding_idx(self) -> int | None:
        """Row of the embedding that never receives gradient (``padding_idx``)."""
        return None

    def image_token_id(self) -> int | None:
        """Placeholder token id replaced by visual embeddings (if multimodal)."""
        return getattr(getattr(self.model, "config", None), "image_token_id", None)

    @torch.no_grad()
    def encode_images(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor | None = None,
        *,
        device: torch.device,
        dtype: torch.dtype,
        **vision_kwargs: Any,
    ) -> torch.Tensor:
        """Run a frozen vision tower + projector once per chunk prior to layer 0.

        Returns flat visual token embeddings of shape ``[N_img_tokens, hidden_size]``
        on ``device`` with ``dtype``.
        """
        getter = getattr(self.model, "get_image_features", None)
        if getter is None:
            raise NotImplementedError(
                f"{type(self.model).__name__} does not implement get_image_features(); "
                "pass pre-projected image_embeds instead"
            )
        vision_module = getattr(getattr(self.model, "model", self.model), "vision_tower", None)
        if vision_module is not None:
            try:
                first_param = next(vision_module.parameters())
                v_dev, v_dtype = first_param.device, first_param.dtype
            except StopIteration:
                v_dev, v_dtype = device, dtype
        else:
            v_dev, v_dtype = device, dtype
        pv = pixel_values.to(device=v_dev, dtype=v_dtype)
        call_kwargs: dict[str, Any] = dict(vision_kwargs)
        if image_grid_thw is not None:
            call_kwargs["image_grid_thw"] = image_grid_thw
        lock = self.__dict__.setdefault("_vision_lock", None)
        if lock is None:
            import threading

            lock = self.__dict__["_vision_lock"] = threading.Lock()
        with lock:
            try:
                out = getter(pv, return_dict=True, **call_kwargs)
            except TypeError:
                out = getter(pv, **call_kwargs)
        feats = getattr(out, "pooler_output", out)
        if isinstance(feats, (list, tuple)):
            feats = torch.cat(list(feats), dim=0)
        return feats.detach().to(device=device, dtype=dtype)

    @abstractmethod
    def make_replica(self, device: torch.device, dtype: torch.dtype) -> Replica:
        """Copies of the embedding, head and output-side modules for one worker."""

    def refresh_replica(self, replica: Replica, io_masters: dict[str, torch.Tensor]) -> None:
        """Copy updated IO masters into a replica. ``io_masters`` is keyed like
        :meth:`io_parameters`."""
        with torch.no_grad():
            for name, master in io_masters.items():
                for target in self.replica_targets(replica, name):
                    target.copy_(master.to(device=target.device, dtype=target.dtype))

    @abstractmethod
    def replica_targets(self, replica: Replica, io_name: str) -> list[torch.Tensor]:
        """Replica tensors that mirror IO parameter ``io_name`` (several when tied)."""

    # -------------------------------------------------------------- compute
    @abstractmethod
    def embed(self, replica: Replica, input_ids: torch.Tensor) -> torch.Tensor:
        """Token ids to the input of layer 0."""

    def anchor_shape(self, input_ids: torch.Tensor) -> tuple[int, ...]:
        """Shape of a layer input for ``input_ids`` (sizes the host anchor arena)."""
        return (*input_ids.shape, self.config.hidden_size)

    def anchor_numel(self, input_ids: torch.Tensor) -> int:
        """Total elements stored in the host anchor arena across the whole schedule."""
        import math

        return math.prod(self.anchor_shape(input_ids)) * len(self.execution_schedule())

    def initial_state(self, replica: Replica, hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Turn embedded ``hidden`` into the differentiable state tuple entering step 0."""
        return (hidden,)

    @abstractmethod
    def chunk_context(self, replica: Replica, input_ids: torch.Tensor, hidden: torch.Tensor,
                      position_ids: torch.Tensor | None = None) -> ChunkContext:
        """Masks, positions and anything else the layers need for this chunk.

        ``position_ids`` (``[rows, width]``) is given for packed chunks: it
        restarts at 0 at every example boundary, and attention must not cross
        one. Adapters without ``supports_packing`` never receive it."""

    @abstractmethod
    def layer_forward(self, index: int, module: nn.Module, hidden: torch.Tensor,
                      context: ChunkContext, carry: Any) -> tuple[torch.Tensor, Any]:
        """Run one layer. ``carry`` is state passed from layer to layer (None for
        most architectures); return the new hidden states and the next carry."""

    def step_forward(
        self,
        step: ScheduleStep,
        module: nn.Module,
        state: tuple[torch.Tensor, ...],
        context: ChunkContext,
        carry: Any,
        replica: Replica,
    ) -> tuple[tuple[torch.Tensor, ...], Any]:
        """Run one scheduled step on a differentiable state tuple.

        Defaults to delegating to :meth:`layer_forward` on ``state[0]``.
        """
        out, next_carry = self.layer_forward(step.layer, module, state[0], context, carry)
        return (out,), next_carry

    def step_replica_params(
        self, step: ScheduleStep, replica: Replica
    ) -> list[tuple[str, nn.Parameter]]:
        """Trainable replica parameters used during ``step`` (e.g. loop message queries)."""
        return []

    @abstractmethod
    def final_hidden(self, replica: Replica, hidden: torch.Tensor) -> torch.Tensor:
        """Last layer output to the normalised hidden states the head reads."""

    def final_hidden_from_state(
        self, replica: Replica, state: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Convert the final state tuple into normalised hidden states for the head."""
        return self.final_hidden(replica, state[0])

    def embedding_grad(self, upstream: torch.Tensor) -> torch.Tensor:
        """Gradient w.r.t. the embedding lookup output, given the gradient
        w.r.t. layer 0's input. Identity unless :meth:`embed` reshapes."""
        return upstream

    def embed_backward(
        self,
        replica: Replica,
        input_ids: torch.Tensor,
        upstream: tuple[torch.Tensor | None, ...],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Back-propagate the step-0 upstream state gradients through :meth:`embed`.

        Returns ``(grad_embedding_lookup, extra_io_param_grads)``.
        """
        up0 = upstream[0]
        if up0 is None:
            raise RuntimeError("step 0 produced no gradient for the embedding output")
        return self.embedding_grad(up0), {}

    # ---------------------------------------------------------------- hooks
    def on_engine_start(self, engine: Any) -> None:  # noqa: B027 - optional hook
        """Called once the engine is built (e.g. to patch kernels)."""

    @classmethod
    def describe(cls) -> str:
        return f"{cls.name} ({', '.join(cls.model_types)})"
