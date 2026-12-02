"""FuSE: memory-first full-parameter training for very large models on one node.

Master weights live in host RAM and stream through the GPUs a layer at a time;
gradients are exchanged per layer and applied by a sharded, factored optimizer,
so GPU memory no longer bounds the model size.
"""

# torch < 2.9 fails with a circular import if torch._dynamo is first imported
# inside a ``torch.device("meta")`` context (as happens when transformers lazily
# imports a modeling module there). Import it up front.
import torch._dynamo  # noqa: F401

from .adapters import ModelAdapter, adapter_for, register_adapter, supported
from .engine import (
    EngineOptions,
    MultimodalChunk,
    MultimodalInput,
    ReferenceSnapshot,
    StreamEngine,
    TopKTargets,
    grpo_loss_and_grad,
)
from .optim import Schedule, ShardedAdafactor
from .weights import HostStore

__version__ = "0.1.0"

__all__ = [
    "EngineOptions",
    "HostStore",
    "ModelAdapter",
    "MultimodalChunk",
    "MultimodalInput",
    "ReferenceSnapshot",
    "Schedule",
    "ShardedAdafactor",
    "StreamEngine",
    "TopKTargets",
    "__version__",
    "adapter_for",
    "grpo_loss_and_grad",
    "register_adapter",
    "supported",
]
