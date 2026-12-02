"""Submit Track 2 (ft-inkling) GPU jobs to Hugging Face Jobs (1x H200, 141 GB).

Packages the local ``halo-ft-inkling`` repository code into a private HF Storage
Bucket (``<user>/halo-runs``), mounts the bucket at ``/outputs`` for persistent
HF caches, datasets, checkpoints, and reports, and launches jobs inside Halo's
official Hopper image (``public.ecr.aws/whitecircle/halo:hopper-1.3.0``).

Requires ``huggingface_hub>=1.8.0`` and ``hf auth login`` (with ``job.write`` and
``repo.write``). Supports ``--dry-run`` to inspect the exact job spec at zero cost.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"


def _pack_repo_tarball(out_tar: Path) -> Path:
    """Pack tracked halo/, scripts/, and examples/ code cleanly (<3 MB)."""
    include_roots = ("halo", "scripts", "examples", "competition")
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel_root in include_roots:
            src = ROOT / rel_root
            if not src.exists():
                continue
            for p in sorted(src.rglob("*")):
                if "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo", ".log"}:
                    continue
                if p.is_file() and p.stat().st_size < 5 * 1024 * 1024:
                    tf.add(p, arcname=str(p.relative_to(ROOT)))
    return out_tar


def _upload_code_to_bucket(bucket_id: str, tar_path: Path) -> str:
    remote_path = f"hf://buckets/{bucket_id}/code/halo-ft-inkling.tar.gz"
    subprocess.run(["hf", "buckets", "cp", str(tar_path), remote_path], check=True)
    return "/outputs/code/halo-ft-inkling.tar.gz"


def _wrap_command(inner_cmd: str, code_tar_in_container: str) -> list[str]:
    bootstrap = (
        "set -euo pipefail; "
        "mkdir -p /tmp/halo_repo /outputs/hf /outputs/runs /outputs/reports; "
        f"tar -xzf {code_tar_in_container} -C /tmp/halo_repo; "
        "cd /tmp/halo_repo; "
        "export PYTHONPATH=/tmp/halo_repo:${PYTHONPATH:-}; "
        f"{inner_cmd}"
    )
    return ["bash", "-lc", bootstrap]


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch Track 2 (ft-inkling) jobs on Hugging Face Jobs")
    ap.add_argument("--bucket", required=True, help="Private HF bucket id, e.g. <user>/halo-runs")
    ap.add_argument("--flavor", default="h200", help="HF Jobs flavor (default: h200 = 1x H200 141GB)")
    ap.add_argument("--timeout", default="2h", help="Max job duration (e.g. 45m, 2h, 4h)")
    ap.add_argument("--name", required=True, help="HF Job name")
    ap.add_argument("--cmd", required=True, help="Command to run inside /tmp/halo_repo")
    ap.add_argument("--skip-upload", action="store_true", help="Reuse code tarball already in bucket")
    ap.add_argument("--dry-run", action="store_true", help="Print spec without submitting")
    args = ap.parse_args()

    from huggingface_hub import Volume, get_token, run_job

    hf_token = os.environ.get("HF_TOKEN") or get_token()
    if not hf_token and not args.dry_run:
        print("ERROR: Not logged in to Hugging Face. Run `hf auth login` or set HF_TOKEN.", file=sys.stderr)
        return 1

    code_tar_in_container = "/outputs/code/halo-ft-inkling.tar.gz"
    if not args.dry_run and not args.skip_upload:
        with tempfile.TemporaryDirectory(prefix="halo_pack_") as tmp:
            tar_path = _pack_repo_tarball(Path(tmp) / "halo-ft-inkling.tar.gz")
            size_kb = tar_path.stat().st_size / 1024.0
            print(f"[hf-jobs] Packed repo code ({size_kb:.1f} KiB) -> {args.bucket}", flush=True)
            code_tar_in_container = _upload_code_to_bucket(args.bucket, tar_path)

    full_cmd = _wrap_command(args.cmd, code_tar_in_container)
    if args.dry_run:
        print(f"[dry-run] image={HALO_HOPPER_IMAGE} flavor={args.flavor} timeout={args.timeout} name={args.name}")
        print(f"[dry-run] bucket={args.bucket} -> /outputs")
        print(f"[dry-run] command={full_cmd}")
        return 0

    job = run_job(
        image=HALO_HOPPER_IMAGE,
        command=full_cmd,
        flavor=args.flavor,
        timeout=args.timeout,
        name=args.name,
        env={
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/outputs/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "PYTHONUNBUFFERED": "1",
        },
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=args.bucket, mount_path="/outputs")],
    )
    print(f"[hf-jobs] Submitted job id={job.id} url={job.url}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
