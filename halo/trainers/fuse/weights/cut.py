"""Cut a checkpoint down to chosen decoder layers, keeping their real weights.

Used to benchmark a huge model on a small machine: keep, say, one dense layer,
two DSA layers and three KDA/MoE layers of GLM-5.3-Flash, renumbered 0..5, with
the real embedding, head and router weights (so routing statistics are real).
Only the safetensors shards that hold the kept tensors are downloaded.

Every per-layer list in the config (``layer_types``, ``mlp_layer_types``, ...)
is sliced to match, layer-index lists (``linear_attn_config.kda_layers``,
``quantization_config.modules_to_not_convert``) are renumbered, and multi-token
prediction layers are dropped.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

INDEX = "model.safetensors.index.json"
SINGLE = "model.safetensors"


def _text(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("text_config") or config


def cut_config(config: dict[str, Any], keep: list[int]) -> dict[str, Any]:
    """A config dict for the kept layers (``keep`` in original numbering)."""
    config = json.loads(json.dumps(config))
    text = _text(config)
    n = text["num_hidden_layers"]
    if sorted(set(keep)) != keep or keep[0] < 0 or keep[-1] >= n:
        raise ValueError(f"keep must be increasing layer indices in [0, {n})")
    new_index = {old: new for new, old in enumerate(keep)}
    for key, value in list(text.items()):
        if isinstance(value, list) and len(value) == n:
            text[key] = [value[i] for i in keep]
    linear = text.get("linear_attn_config")
    if isinstance(linear, dict):
        for key in ("kda_layers", "full_attn_layers"):
            if isinstance(linear.get(key), list):
                linear[key] = [new_index[i] for i in linear[key] if i in new_index]
    if isinstance(text.get("first_k_dense_replace"), int):
        text["first_k_dense_replace"] = sum(1 for i in keep if i < text["first_k_dense_replace"])
    text["num_hidden_layers"] = len(keep)
    if "num_nextn_predict_layers" in text:
        text["num_nextn_predict_layers"] = 0
    quant = config.get("quantization_config")
    if isinstance(quant, dict) and isinstance(quant.get("modules_to_not_convert"), list):
        out = []
        for name in quant["modules_to_not_convert"]:
            renamed = _rename(name, new_index, n)
            if renamed is not None:
                out.append(renamed)
        quant["modules_to_not_convert"] = out
    return config


_LAYER = re.compile(r"((?:^|\.)(?:language_model\.)?layers\.)(\d+)(\.|$)")


def _is_vision(name: str) -> bool:
    return "visual" in name or "vision" in name


def _rename(name: str, new_index: dict[int, int], n_layers: int) -> str | None:
    """``name`` with its decoder layer renumbered; None when that layer is dropped."""
    if _is_vision(name):
        return name
    match = _LAYER.search(name)
    if not match:
        return name
    old = int(match.group(2))
    if old >= n_layers or old not in new_index:
        return None
    return name[:match.start(2)] + str(new_index[old]) + name[match.end(2):]


def cut_checkpoint(source: str, keep: list[int], out: str | Path, *,
                   revision: str | None = None, delete_downloads: bool = False,
                   vision: bool = True, log=print) -> Path:
    """Write a loadable checkpoint with only layers ``keep`` (plus everything
    outside the decoder stack) to ``out``. ``source`` is a local directory or
    a Hugging Face repo id. ``vision=False`` leaves out a vision tower (it is
    then randomly initialised on load, which a decoder benchmark never uses)."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    local = Path(source)

    def fetch(filename: str) -> Path:
        if local.is_dir():
            return local / filename
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(source, filename, revision=revision))

    config = json.loads(fetch("config.json").read_text())
    n = _text(config)["num_hidden_layers"]
    new_index = {old: new for new, old in enumerate(keep)}
    try:
        weight_map = json.loads(fetch(INDEX).read_text())["weight_map"]
    except Exception:  # noqa: BLE001 - single-file checkpoints have no index
        with safe_open(str(fetch(SINGLE)), "pt") as handle:
            weight_map = dict.fromkeys(handle.keys(), SINGLE)
    wanted: dict[str, list[tuple[str, str]]] = {}
    for name, shard in weight_map.items():
        if not vision and _is_vision(name):
            continue
        renamed = _rename(name, new_index, n)
        if renamed is not None:
            wanted.setdefault(shard, []).append((name, renamed))
    new_map: dict[str, str] = {}
    total = 0
    for i, (shard, names) in enumerate(sorted(wanted.items())):
        path = fetch(shard)
        tensors = {}
        with safe_open(str(path), "pt") as handle:
            for old, new in names:
                tensors[new] = handle.get_tensor(old)
        target = f"model-{i + 1:05d}-of-{len(wanted):05d}.safetensors"
        save_file(tensors, str(out / target), metadata={"format": "pt"})
        total += sum(t.numel() * t.element_size() for t in tensors.values())
        for new in tensors:
            new_map[new] = target
        log(f"cut: {shard} -> {target} ({len(tensors)} tensors)")
        del tensors
        if delete_downloads and not local.is_dir():
            path.resolve().unlink(missing_ok=True)  # the cached blob, not the symlink
    (out / INDEX).write_text(json.dumps({"metadata": {"total_size": total},
                                         "weight_map": new_map}, indent=1))
    (out / "config.json").write_text(json.dumps(cut_config(config, keep), indent=1))
    for extra in ("generation_config.json", "tokenizer.json", "tokenizer_config.json",
                  "special_tokens_map.json", "chat_template.jinja"):
        try:
            shutil.copy(fetch(extra), out / extra)
        except Exception:  # noqa: BLE001 - optional files
            pass
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", help="local checkpoint dir or Hugging Face repo id")
    parser.add_argument("--keep", required=True, help="comma-separated original layer indices")
    parser.add_argument("--out", required=True)
    parser.add_argument("--delete-downloads", action="store_true")
    parser.add_argument("--no-vision", action="store_true")
    args = parser.parse_args(argv)
    cut_checkpoint(args.source, [int(i) for i in args.keep.split(",")], args.out,
                   delete_downloads=args.delete_downloads, vision=not args.no_vision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
