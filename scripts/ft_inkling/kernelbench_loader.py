"""Zero-API-key loader for Stanford's public ScalingIntelligence/KernelBench (L1 + L2).

Provides a strictly deterministic, zero-overlap train / held-out eval split:
- ``kb_eval``  (50 problems): ``problem_id % 4 == 0`` across ``level_1`` (25) + ``level_2`` (25).
  Never seen during training; serves as an external third-party generalization exam.
- ``kb_train`` (150 problems): ``problem_id % 4 != 0`` across ``level_1`` (75) + ``level_2`` (75).
  Used for diverse online GPU-verified self-play alongside our disjoint Triton/CUDA ops.

Uses authentic KernelBench ``class ModelNew(nn.Module)`` verification (identical ``__init__``
and ``state_dict`` sync, 3-seed numerical parity, L2-flushed CUDA-event speedup, AST audit).
"""

from __future__ import annotations

import ast
from typing import Any

from scripts.ft_inkling.verifier import KernelProblem


def _is_eval_id(problem_id: int) -> bool:
    return (int(problem_id) % 4) == 0


def _to_kernel_problem(row: dict[str, Any], level: str) -> KernelProblem | None:
    code = (row.get("code") or "").strip()
    if "class Model(" not in code or "def get_inputs(" not in code or "def get_init_inputs(" not in code:
        return None
    try:
        ast.parse(code)
    except SyntaxError:
        return None

    pid_int = int(row.get("problem_id", 0))
    raw_name = str(row.get("name") or f"{level}_{pid_int}").strip()
    split_tag = "kb_eval" if _is_eval_id(pid_int) else "kb_train"
    # Normalize problem_id cleanly: e.g. kb_l1_004_Matrix_vector_multiplication_
    short_name = raw_name[:40]
    lvl_short = "l1" if level == "level_1" else "l2"
    return KernelProblem(
        problem_id=f"kb_{lvl_short}_{pid_int:03d}_{short_name}",
        category=f"kernelbench_{lvl_short}",
        target_lang="triton",
        title=f"KernelBench {level}: {raw_name}",
        description=(
            f"Accelerate the PyTorch `nn.Module` (`{raw_name}`) from ScalingIntelligence/KernelBench "
            f"({level}) by replacing its slow operations with a custom Triton or CUDA C++ GPU kernel "
            f"inside `class ModelNew(nn.Module)`."
        ),
        reference_code=code,
        entry_point="ModelNew",
        rtol=1e-2,
        atol=1e-2,
        split=split_tag,
        mode="module",
    )


def get_kernelbench_problems(
    split: str = "eval",
    levels: tuple[str, ...] = ("level_1", "level_2"),
) -> list[KernelProblem]:
    """Load ScalingIntelligence/KernelBench problems for ``eval``, ``train``, or ``all``."""
    from datasets import load_dataset

    out: list[KernelProblem] = []
    for level in levels:
        ds = load_dataset("ScalingIntelligence/KernelBench", split=level)
        rows = sorted(list(ds), key=lambda r: int(r.get("problem_id", 0)))
        for row in rows:
            pid_int = int(row.get("problem_id", 0))
            is_ev = _is_eval_id(pid_int)
            if split == "eval" and not is_ev:
                continue
            if split == "train" and is_ev:
                continue
            if split not in ("eval", "train", "all"):
                raise ValueError(f"Unknown KernelBench split: {split!r}")
            kp = _to_kernel_problem(row, level)
            if kp is not None:
                out.append(kp)
    return out
