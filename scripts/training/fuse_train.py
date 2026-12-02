"""Full-parameter single-GPU streaming post-training (SFT / GRPO / CISPO) via Halo + FuSE.

Examples:
    python scripts/training/fuse_train.py plan configs/ft_inkling/fuse_sft.yaml
    python scripts/training/fuse_train.py train configs/ft_inkling/fuse_sft.yaml
    python scripts/training/fuse_train.py export configs/ft_inkling/fuse_sft.yaml runs/x/checkpoints/latest --out runs/x/hf
"""

from __future__ import annotations

from halo.trainers.fuse.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
