"""Command line: ``fuse train | plan | probe | export | models``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cmd_train(args) -> int:
    from . import config as cfg
    from .train import train

    config = cfg.load(args.config, args.set)
    result = train(config)
    print(json.dumps({k: v for k, v in result.items() if k != "last"}, indent=2))
    return 0


def _cmd_plan(args) -> int:
    from . import config as cfg
    from .plan import plan
    from .train import resolve_devices

    config = cfg.load(args.config, args.set)
    workers = args.workers or len(resolve_devices(config.engine.devices))
    print(json.dumps(plan(config, workers), indent=2))
    return 0


def _cmd_export(args) -> int:
    from safetensors.torch import load_file

    from . import config as cfg
    from .adapters import adapter_for
    from .train.trainer import load_model
    from .utils import parse_dtype
    from .weights.export import export_weights

    config = cfg.load(args.config, args.set)
    checkpoint = Path(args.checkpoint)
    tokenizer, model = load_model(config)
    adapter = adapter_for(model, config.model.adapter)
    layers = [load_file(str(checkpoint / "masters" / f"layer_{i:05d}.safetensors"))
              for i in range(adapter.num_layers())]
    io_path = checkpoint / "io.safetensors"
    io_masters = load_file(str(io_path)) if io_path.exists() else {}
    out = export_weights(adapter, layers, io_masters, Path(args.out),
                         dtype=parse_dtype(args.dtype or config.export.dtype),
                         shard_bytes=int(config.export.shard_gib * 2**30), tokenizer=tokenizer)
    print(f"exported to {out}")
    return 0


def _cmd_models(_args) -> int:
    from .adapters import supported

    for key, cls in supported().items():
        print(f"{key:20s} {cls}")
    return 0


def _cmd_probe(args) -> int:
    from .tune.probe import main as probe_main

    return probe_main(out=args.out, disk=args.disk, quick=args.quick)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fuse", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def with_config(p):
        p.add_argument("config", help="run config (YAML)")
        p.add_argument("--set", action="append", default=[], metavar="SECTION.FIELD=VALUE",
                       help="override a config value (repeatable)")
        return p

    with_config(sub.add_parser("train", help="run full-parameter SFT or GRPO/CISPO RLVR")).set_defaults(fn=_cmd_train)
    p = with_config(sub.add_parser("plan", help="estimate host and GPU memory"))
    p.add_argument("--workers", type=int, default=0)
    p.set_defaults(fn=_cmd_plan)
    p = with_config(sub.add_parser("export", help="checkpoint to Hugging Face format"))
    p.add_argument("checkpoint", help="checkpoint directory (e.g. runs/x/checkpoints/latest)")
    p.add_argument("--out", required=True)
    p.add_argument("--dtype", default=None)
    p.set_defaults(fn=_cmd_export)
    sub.add_parser("models", help="list supported architectures").set_defaults(fn=_cmd_models)
    p = sub.add_parser("probe", help="measure this machine (FLOP/s, bandwidths, RAM, disk)")
    p.add_argument("--out", help="also write the JSON here")
    p.add_argument("--disk", help="directory to time checkpoint writes in")
    p.add_argument("--quick", action="store_true")
    p.set_defaults(fn=_cmd_probe)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
