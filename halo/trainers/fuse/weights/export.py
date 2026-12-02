"""Write trained weights back out as a standard Hugging Face checkpoint."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from ..engine import StreamEngine


def _full_state(adapter, layers: list[dict[str, torch.Tensor]],
                io_masters: dict[str, torch.Tensor], dtype: torch.dtype | None):
    """Yield (name, tensor) for the whole model: trained decoder masters, trained
    IO masters, then any frozen tensors the model still holds.

    Decoder tensors stored in FP32 (router biases and the like) stay FP32;
    other floating tensors become ``dtype``. FP8 frozen tensors are
    dequantised with their scales.
    """
    from .fp8 import dequantize_blockwise, is_fp8, scale_name_for

    def narrow(tensor: torch.Tensor) -> torch.Tensor:
        # Always a fresh tensor: masters are views into shared layer buffers.
        tensor = tensor.detach().cpu()
        if dtype is None or not tensor.is_floating_point() or tensor.dtype == torch.float32:
            return tensor.clone()
        return tensor.to(dtype, copy=True)

    emitted: set[str] = set()
    for index, master in enumerate(layers):
        prefix = adapter.layer_prefix(index)
        for key, value in master.items():
            emitted.add(prefix + key)
            yield prefix + key, narrow(value)
    for name, value in io_masters.items():
        emitted.add(name)
        yield name, value.detach().cpu().to(dtype or value.dtype)
    layers_prefix = adapter.layer_prefix(0)[: -len("0.")]
    state = adapter.model.state_dict()
    trained = {parameter.data_ptr() for _, parameter in adapter.io_parameters()}
    for name, tensor in state.items():
        if name in emitted or name.startswith(layers_prefix) or tensor.device.type == "meta":
            continue
        if tensor.data_ptr() in trained:
            continue  # a tied alias of a trained IO parameter (e.g. lm_head)
        if name.endswith("_scale_inv"):
            continue
        if is_fp8(tensor):
            scale = scale_name_for(name, state)
            if scale is None:
                raise KeyError(f"frozen FP8 tensor {name} has no scale")
            yield name, dequantize_blockwise(tensor.cpu(), state[scale].cpu(), dtype or torch.bfloat16)
            continue
        yield name, narrow(tensor)


def export_hf(engine: StreamEngine, out_dir: Path, *, dtype: torch.dtype | None = torch.bfloat16,
              shard_bytes: int = 5 * 2**30, tokenizer: Any = None) -> Path:
    """Export the engine's current weights (see :func:`export_weights`)."""
    engine.sync_resident_to_host()
    return export_weights(engine.adapter, engine.store.layers, engine.io_masters, out_dir,
                          dtype=dtype, shard_bytes=shard_bytes, tokenizer=tokenizer)


def export_weights(adapter, layers: list[dict[str, torch.Tensor]],
                   io_masters: dict[str, torch.Tensor], out_dir: Path, *,
                   dtype: torch.dtype | None = torch.bfloat16, shard_bytes: int = 5 * 2**30,
                   tokenizer: Any = None) -> Path:
    """Save a loadable ``from_pretrained`` directory.

    Decoder tensors the source kept in FP32 (router biases and similar) stay
    FP32; everything else is cast to ``dtype``. Quantisation settings are
    dropped from the config because the exported weights are unquantised.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards: list[dict[str, torch.Tensor]] = [{}]
    sizes = [0]
    for name, tensor in _full_state(adapter, layers, io_masters, dtype):
        nbytes = tensor.numel() * tensor.element_size()
        if sizes[-1] and sizes[-1] + nbytes > shard_bytes:
            shards.append({})
            sizes.append(0)
        shards[-1][name] = tensor.contiguous()
        sizes[-1] += nbytes
    weight_map: dict[str, str] = {}
    if len(shards) == 1:
        save_file(shards[0], str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    else:
        for i, shard in enumerate(shards, start=1):
            filename = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
            save_file(shard, str(out_dir / filename), metadata={"format": "pt"})
            for name in shard:
                weight_map[name] = filename
        index = {"metadata": {"total_size": sum(sizes)}, "weight_map": weight_map}
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    config = copy.deepcopy(adapter.model.config)
    for holder in (config, getattr(config, "text_config", None)):
        if holder is not None and hasattr(holder, "quantization_config"):
            delattr(holder, "quantization_config")
    if dtype is not None:
        config.dtype = dtype
    config.save_pretrained(out_dir)
    generation = getattr(adapter.model, "generation_config", None)
    if generation is not None:
        try:
            generation.save_pretrained(out_dir)
        except Exception:  # pragma: no cover - generation configs are optional
            pass
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
    return out_dir
