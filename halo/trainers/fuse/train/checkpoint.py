"""Checkpoints: host masters, IO masters, optimizer state and trainer state.

Optimizer state is saved in whole-tensor form, so a run can resume on a
different number of workers. Writes go to a temporary directory that is
renamed into place, so a crash never leaves a half-written checkpoint as
``latest``.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from ..engine import StreamEngine
from ..utils import device_ctx

FORMAT_VERSION = 1


def save_checkpoint(engine: StreamEngine, directory: Path, trainer_state: dict[str, Any]) -> Path:
    engine.sync_resident_to_host()
    directory = Path(directory)
    tmp = directory.with_name(directory.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "masters").mkdir(parents=True)
    for index, master in enumerate(engine.store.layers):
        # Masters are views into one layer buffer; safetensors needs owners.
        save_file({k: v.clone() for k, v in master.items()},
                  str(tmp / "masters" / f"layer_{index:05d}.safetensors"))
    if engine.io_masters:
        save_file({k: v.detach().cpu().contiguous() for k, v in engine.io_masters.items()},
                  str(tmp / "io.safetensors"))
    torch.save(engine.optimizer.gathered_state(), tmp / "optimizer.pt")
    state = {"format": FORMAT_VERSION, "engine_step": engine.step_index, "lr": engine.lr,
             "n_layers": len(engine.store), "trainer": trainer_state}
    (tmp / "state.json").write_text(json.dumps(state, indent=2))
    if directory.exists():
        shutil.rmtree(directory)
    os.replace(tmp, directory)
    return directory


@torch.no_grad()
def load_checkpoint(engine: StreamEngine, directory: Path) -> dict[str, Any]:
    """Restore ``engine`` in place; returns the saved trainer state."""
    directory = Path(directory)
    state = json.loads((directory / "state.json").read_text())
    if state.get("format") != FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format {state.get('format')}")
    if state["n_layers"] != len(engine.store):
        raise ValueError(f"checkpoint has {state['n_layers']} layers, model has {len(engine.store)}")
    for index, master in enumerate(engine.store.layers):
        saved = load_file(str(directory / "masters" / f"layer_{index:05d}.safetensors"))
        if set(saved) != set(master):
            raise ValueError(f"layer {index}: checkpoint keys do not match the model")
        for key, tensor in master.items():
            tensor.copy_(saved[key])
    engine.sync_host_to_resident()
    if engine.io_masters:
        saved = load_file(str(directory / "io.safetensors"))
        for name, tensor in engine.io_masters.items():
            tensor.copy_(saved[name])
        for replica in engine.replicas:
            engine.adapter.refresh_replica(replica, engine.io_masters)
    whole = torch.load(directory / "optimizer.pt", weights_only=False)
    engine.optimizer.state.clear()
    for layer in range(len(engine.store)):
        kind = engine.kinds[layer]
        plan = engine._plan(kind, engine.slots[0][0].modules[kind])
        for name, owner, rows in plan:
            saved_piece = whole.get((layer, name))
            if saved_piece is None:
                continue
            with device_ctx(engine.devices[owner]):
                engine.optimizer.load_piece(((layer, name), rows.start if rows is not None else 0),
                                            saved_piece, rows, engine.devices[owner])
    for name in engine.io_masters:
        saved_piece = whole.get(("io", name))
        if saved_piece is not None:
            engine.optimizer.load_piece((("io", name), 0), saved_piece, None, engine.io_device)
    engine.step_index = state["engine_step"]
    engine.set_lr(state["lr"])
    return state["trainer"]


def latest_checkpoint(output_dir: Path) -> Path | None:
    path = Path(output_dir) / "checkpoints" / "latest"
    return path if (path / "state.json").exists() else None
