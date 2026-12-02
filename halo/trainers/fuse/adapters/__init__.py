"""Model adapters and the registry that picks one for a model.

Register a new architecture with :func:`register_adapter`; FuSE then finds it
by ``config.model_type`` or by the adapter's ``name``.
"""

from __future__ import annotations

from torch import nn

from .base import ChunkContext, ModelAdapter, Replica, ScheduleStep
from .hf_decoder import HFDecoderAdapter

_REGISTRY: dict[str, type[ModelAdapter]] = {}


def register_adapter(adapter: type[ModelAdapter]) -> type[ModelAdapter]:
    """Register an adapter class (usable as a decorator)."""
    if not adapter.name:
        raise ValueError(f"{adapter.__name__} needs a non-empty name")
    for key in (adapter.name, *adapter.model_types):
        existing = _REGISTRY.get(key)
        if existing is not None and existing is not adapter:
            raise ValueError(f"{key!r} is already handled by {existing.__name__}")
        _REGISTRY[key] = adapter
    return adapter


def adapter_for(model: nn.Module, name: str | None = None) -> ModelAdapter:
    """Build the adapter for ``model``: by explicit ``name``, else by model type."""
    config = getattr(model, "config", None)
    key = name or getattr(getattr(config, "text_config", config), "model_type", None)
    if key not in _REGISTRY:
        model_type = getattr(config, "model_type", None)
        if name is None and model_type in _REGISTRY:
            key = model_type
        else:
            raise KeyError(
                f"no FuSE adapter for {key!r}. Supported: {', '.join(sorted(_REGISTRY))}. "
                "See docs/ADDING_A_MODEL.md to add one."
            )
    return _REGISTRY[key](model)


def supported() -> dict[str, str]:
    return {key: cls.__name__ for key, cls in sorted(_REGISTRY.items())}


from .glm5_next import Glm5NextAdapter  # noqa: E402
from .inkling2_loop import Inkling2LoopAdapter  # noqa: E402

register_adapter(HFDecoderAdapter)
register_adapter(Glm5NextAdapter)
register_adapter(Inkling2LoopAdapter)

__all__ = [
    "ChunkContext",
    "Glm5NextAdapter",
    "HFDecoderAdapter",
    "Inkling2LoopAdapter",
    "ModelAdapter",
    "Replica",
    "ScheduleStep",
    "adapter_for",
    "register_adapter",
    "supported",
]
