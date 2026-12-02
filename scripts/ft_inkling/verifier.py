"""Hardened GPU kernel verifier with kernelbench.com-style anti-hack checks.

Evaluates candidate Triton or inline CUDA C++ implementations of a PyTorch
reference operator inside an isolated subprocess so illegal CUDA memory
accesses or hangs never poison the caller (eval runner or GRPO rollout worker).

Zero external API keys required.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class KernelProblem:
    """Self-contained PyTorch-to-GPU-kernel optimization task."""

    problem_id: str
    category: str
    target_lang: str  # "triton" or "cuda"
    title: str
    description: str
    reference_code: str  # defines reference_fn(*args)+get_inputs OR KernelBench Model+get_inputs+get_init_inputs
    entry_point: str = "kernel_fn"  # "kernel_fn" (fn mode) or "ModelNew" (module mode)
    rtol: float = 1e-2
    atol: float = 1e-2
    split: str = "eval"  # "eval", "train", "fuse_rsi", "kb_eval", "kb_train"
    mode: str = "fn"  # "fn" (stateless function) or "module" (KernelBench nn.Module)


@dataclass
class VerifyResult:
    problem_id: str
    extracted: bool = False
    audit_ok: bool = False
    compiled: bool = False
    correct: bool = False
    fast_1: bool = False
    eager_ms: float = 0.0
    kernel_ms: float = 0.0
    speedup: float = 0.0
    max_abs_err: float = float("inf")
    reward: float = 0.0
    error: str = ""
    audit_reason: str = ""
    code: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not math.isfinite(d["max_abs_err"]):
            d["max_abs_err"] = None
        return d


_FENCE_RE = re.compile(r"```(?:python|py|triton|cuda)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

_FORBIDDEN_IMPORTS = {
    "subprocess",
    "ctypes",
    "multiprocessing",
    "threading",
    "socket",
    "urllib",
    "requests",
    "http",
    "shutil",
    "pathlib",
    "inspect",
    "gc",
    "sys",
    "os",
    "signal",
}

_FORBIDDEN_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
}


def extract_code(text: str, entry_point: str = "kernel_fn") -> str:
    """Extract the last fenced Python code block matching entry_point, or raw code."""
    if not text:
        return ""
    marker = f"class {entry_point}" if entry_point[:1].isupper() else f"def {entry_point}"
    blocks = _FENCE_RE.findall(text)
    if blocks:
        for blk in reversed(blocks):
            if marker in blk:
                return blk.strip()
        return blocks[-1].strip()
    stripped = text.strip()
    if marker in stripped:
        return stripped
    return ""


def audit_candidate_code(
    code: str,
    entry_point: str = "kernel_fn",
    mode: str = "fn",
) -> tuple[bool, str]:
    """Static AST anti-reward-hack audit (kernelbench.com-style).

    Enforces:
    1. Valid Python syntax with ``def <entry_point>(...)`` (fn mode) or
       ``class <entry_point>(...): def forward(...)`` (module mode).
    2. Must define and invoke a genuine GPU kernel: either a ``@triton.jit`` /
       ``@triton.autotune`` kernel or ``load_inline`` CUDA C++ extension.
    3. Forbids OS/subprocess/network/reflection escapes, ``torch.compile``
       wrappers, or calling ``reference_fn``.
    """
    if not code or not code.strip():
        return False, "empty code"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax error: {exc}"

    has_entry = False
    has_forward = False
    has_triton_jit = False
    has_cuda_inline = False
    has_triton_launch = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_IMPORTS or root == "ref_mod":
                    return False, f"forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_IMPORTS or root == "ref_mod":
                return False, f"forbidden import-from: {node.module}"
        elif isinstance(node, ast.ClassDef):
            if mode == "module" and node.name == entry_point:
                has_entry = True
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "forward":
                        has_forward = True
        elif isinstance(node, ast.FunctionDef):
            if mode != "module" and node.name == entry_point:
                has_entry = True
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                if "triton.jit" in dec_src or dec_src == "jit" or "triton.autotune" in dec_src:
                    has_triton_jit = True
        elif isinstance(node, ast.Subscript):
            # Triton launches look like kernel[grid](...)
            if isinstance(node.value, ast.Name) and isinstance(node.ctx, ast.Load):
                has_triton_launch = True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in _FORBIDDEN_CALLS:
                    return False, f"forbidden builtin call: {node.func.id}"
                if node.func.id == "reference_fn":
                    return False, "calls reference_fn directly"
                if node.func.id == "load_inline":
                    has_cuda_inline = True
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr == "compile":
                    return False, "torch.compile shortcut is disallowed; write a custom kernel"
                if attr == "load_inline":
                    has_cuda_inline = True
                if attr in {"system", "popen", "fork", "execv", "eval", "exec"}:
                    return False, f"forbidden attribute call: {attr}"

    if not has_entry:
        kind = f"class {entry_point}" if mode == "module" else f"def {entry_point}(...)"
        return False, f"missing entry point {kind}"
    if mode == "module" and not has_forward:
        return False, f"class {entry_point} missing forward(...) method"
    if not (has_triton_jit or has_cuda_inline):
        return False, "no @triton.jit or CUDA load_inline kernel found"
    if has_triton_jit and not has_triton_launch and not has_cuda_inline:
        return False, "@triton.jit defined but never launched with kernel[grid](...)"
    return True, "ok"


def compute_reward(result: VerifyResult) -> float:
    """Shaped RLVR reward for GRPO training.

    - 0.00: failed extraction, audit, or compile/runtime crash
    - 0.15: compiled & ran custom kernel without crashing, but failed numerical parity
    - 0.50..1.50: passed all parity + anti-hack checks, scaled smoothly by real H100 speedup
    """
    if not (result.extracted and result.audit_ok and result.compiled):
        return 0.0
    if not result.correct:
        return 0.15
    if result.speedup <= 0.0:
        return 0.50
    if result.speedup < 1.0:
        return round(0.50 + 0.30 * result.speedup, 4)
    # Correct and faster than PyTorch eager: 0.80 + 0.35 * log2(speedup), capped at 2.0
    bonus = 0.35 * math.log2(max(result.speedup, 1.0))
    return round(min(2.0, 0.80 + bonus), 4)


_WORKER_SCRIPT = r'''
import importlib.util
import json
import math
import statistics
import sys
import traceback
from pathlib import Path
import torch

def _to_tuple(out):
    if isinstance(out, tuple):
        return out
    return (out,)

def _clone_args(args):
    out = []
    for a in args:
        if isinstance(a, torch.Tensor):
            out.append(a.clone())
        else:
            out.append(a)
    return tuple(out)

def _load_module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def main():
    payload_path = Path(sys.argv[1])
    tmpdir = payload_path.parent
    with open(payload_path, "r") as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    if is_cuda:
        import os
        maj, mn = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{mn}"

    ref_file = tmpdir / "ref_mod.py"
    ref_file.write_text(cfg["reference_code"], encoding="utf-8")
    ref_mod = _load_module_from_file("ref_mod", ref_file)

    cand_file = tmpdir / "cand_mod.py"
    cand_file.write_text(cfg["candidate_code"], encoding="utf-8")
    mode = cfg.get("mode", "fn")
    try:
        cand_mod = _load_module_from_file("cand_mod", cand_file)
        if mode == "module":
            torch.manual_seed(0)
            if is_cuda:
                torch.cuda.manual_seed_all(0)
            init_args = ref_mod.get_init_inputs()
            if not isinstance(init_args, (list, tuple)):
                init_args = [init_args]
            ref_model = ref_mod.Model(*init_args).to(device).eval()

            torch.manual_seed(0)
            if is_cuda:
                torch.cuda.manual_seed_all(0)
            init_args_c = ref_mod.get_init_inputs()
            if not isinstance(init_args_c, (list, tuple)):
                init_args_c = [init_args_c]
            cand_cls = getattr(cand_mod, cfg["entry_point"])
            cand_model = cand_cls(*init_args_c).to(device).eval()

            # Sync matching named parameters/buffers for exact parity
            ref_sd = ref_model.state_dict()
            cand_sd = cand_model.state_dict()
            with torch.no_grad():
                for k, v in ref_sd.items():
                    if k in cand_sd and cand_sd[k].shape == v.shape:
                        cand_sd[k].copy_(v.to(dtype=cand_sd[k].dtype, device=cand_sd[k].device))

            reference_fn = ref_model
            kernel_fn = cand_model

            def get_inputs(seed, dev):
                torch.manual_seed(seed)
                if dev.type == "cuda":
                    torch.cuda.manual_seed_all(seed)
                raw = ref_mod.get_inputs()
                if not isinstance(raw, (list, tuple)):
                    raw = [raw]
                return tuple(x.to(dev) if isinstance(x, torch.Tensor) else x for x in raw)
        else:
            reference_fn = ref_mod.reference_fn
            get_inputs = ref_mod.get_inputs
            kernel_fn = getattr(cand_mod, cfg["entry_point"])
    except Exception as exc:
        print(json.dumps({"compiled": False, "error": f"import/compile: {exc}"}))
        return

    rtol = float(cfg["rtol"])
    atol = float(cfg["atol"])
    seeds = cfg.get("seeds", [0, 1, 2])
    max_err_all = 0.0

    # 1. Multi-seed correctness verification + anti-mutation / shape / dtype check
    for seed in seeds:
        base_args = get_inputs(seed, device)
        ref_args = _clone_args(base_args)
        cand_args = _clone_args(base_args)
        try:
            with torch.no_grad():
                ref_out = _to_tuple(reference_fn(*ref_args))
                cand_out = _to_tuple(kernel_fn(*cand_args))
            if is_cuda:
                torch.cuda.synchronize()
        except Exception as exc:
            print(json.dumps({"compiled": False, "error": f"runtime(seed={seed}): {exc}"}))
            return

        if len(cand_out) != len(ref_out):
            print(json.dumps({
                "compiled": True,
                "correct": False,
                "error": f"output count mismatch: got {len(cand_out)}, expected {len(ref_out)}",
            }))
            return

        for idx, (co, ro) in enumerate(zip(cand_out, ref_out)):
            if not isinstance(co, torch.Tensor):
                print(json.dumps({"compiled": True, "correct": False, "error": f"output[{idx}] is not a Tensor"}))
                return
            if co.shape != ro.shape:
                print(json.dumps({
                    "compiled": True,
                    "correct": False,
                    "error": f"shape mismatch output[{idx}]: {tuple(co.shape)} vs {tuple(ro.shape)}",
                }))
                return
            if co.dtype != ro.dtype:
                print(json.dumps({
                    "compiled": True,
                    "correct": False,
                    "error": f"dtype mismatch output[{idx}]: {co.dtype} vs {ro.dtype}",
                }))
                return
            cf = co.float()
            rf = ro.float()
            if not torch.isfinite(cf).all():
                print(json.dumps({"compiled": True, "correct": False, "error": f"non-finite values in output[{idx}]"}))
                return
            abs_err = (cf - rf).abs().max().item() if cf.numel() else 0.0
            max_err_all = max(max_err_all, abs_err)
            if not torch.allclose(cf, rf, rtol=rtol, atol=atol):
                rel_err = ((cf - rf).abs() / (rf.abs() + 1e-6)).max().item() if cf.numel() else 0.0
                print(json.dumps({
                    "compiled": True,
                    "correct": False,
                    "max_abs_err": max_err_all,
                    "error": f"parity fail(seed={seed}, out={idx}): max_abs={abs_err:.4e}, max_rel={rel_err:.4e}",
                }))
                return

    # 2. Benchmark on CUDA with L2 cache flush + CUDA events (median)
    if not is_cuda or not cfg.get("benchmark", True):
        print(json.dumps({
            "compiled": True,
            "correct": True,
            "max_abs_err": max_err_all,
            "eager_ms": 0.0,
            "kernel_ms": 0.0,
            "speedup": 1.0,
        }))
        return

    bench_args = get_inputs(42, device)
    warmup = int(cfg.get("warmup", 8))
    iters = int(cfg.get("iters", 25))
    # 64 MiB L2 flush buffer (H100 L2 is 50 MiB)
    l2_buf = torch.empty(16 * 1024 * 1024, dtype=torch.int32, device=device)

    def _bench(fn):
        for _ in range(warmup):
            args = _clone_args(bench_args)
            with torch.no_grad():
                fn(*args)
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            args = _clone_args(bench_args)
            l2_buf.zero_()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.no_grad():
                fn(*args)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        return statistics.median(times)

    eager_ms = _bench(reference_fn)
    kernel_ms = _bench(kernel_fn)
    speedup = (eager_ms / kernel_ms) if kernel_ms > 0 else 0.0

    print(json.dumps({
        "compiled": True,
        "correct": True,
        "max_abs_err": max_err_all,
        "eager_ms": eager_ms,
        "kernel_ms": kernel_ms,
        "speedup": speedup,
    }))

if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(json.dumps({"compiled": False, "error": traceback.format_exc()[-600:]}))
'''


def verify_candidate(
    problem: KernelProblem,
    completion_text: str,
    *,
    timeout_s: float = 55.0,
    benchmark: bool = True,
    warmup: int = 8,
    iters: int = 25,
    python_exe: str | None = None,
) -> VerifyResult:
    """Verify and benchmark one candidate kernel completion in an isolated subprocess."""
    res = VerifyResult(problem_id=problem.problem_id)
    code = extract_code(completion_text, entry_point=problem.entry_point)
    if not code:
        res.error = "no python code block found"
        return res
    res.extracted = True
    res.code = code

    audit_ok, audit_reason = audit_candidate_code(
        code, entry_point=problem.entry_point, mode=problem.mode
    )
    res.audit_ok = audit_ok
    res.audit_reason = audit_reason
    if not audit_ok:
        res.error = f"audit failed: {audit_reason}"
        return res

    payload = {
        "reference_code": problem.reference_code,
        "candidate_code": code,
        "entry_point": problem.entry_point,
        "mode": problem.mode,
        "rtol": problem.rtol,
        "atol": problem.atol,
        "benchmark": benchmark,
        "warmup": warmup,
        "iters": iters,
        "seeds": [0, 1, 2],
    }
    exe = python_exe or sys.executable
    with tempfile.TemporaryDirectory(prefix="halo_kverify_") as tmpdir:
        payload_path = Path(tmpdir) / "payload.json"
        worker_path = Path(tmpdir) / "worker.py"
        payload_path.write_text(json.dumps(payload), encoding="utf-8")
        worker_path.write_text(_WORKER_SCRIPT, encoding="utf-8")
        env = os.environ.copy()
        env.setdefault("TORCH_EXTENSIONS_DIR", str(Path(tmpdir) / "torch_ext"))
        env.setdefault("TRITON_CACHE_DIR", str(Path(tmpdir) / "triton_cache"))
        env.setdefault("MAX_JOBS", "8")
        if "TORCH_CUDA_ARCH_LIST" not in env:
            try:
                import torch as _t

                if _t.cuda.is_available():
                    _maj, _mn = _t.cuda.get_device_capability(0)
                    env["TORCH_CUDA_ARCH_LIST"] = f"{_maj}.{_mn}"
            except Exception:
                pass
        try:
            proc = subprocess.run(
                [exe, str(worker_path), str(payload_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired:
            res.error = f"timeout after {timeout_s:.0f}s"
            return res

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        stderr_tail = proc.stderr.strip()[-400:] if proc.stderr else f"exit={proc.returncode}"
        res.error = f"worker crashed: {stderr_tail}"
        return res

    try:
        out = json.loads(lines[-1])
    except json.JSONDecodeError:
        res.error = f"bad worker output: {lines[-1][-300:]}"
        return res

    res.compiled = bool(out.get("compiled", False))
    res.correct = bool(out.get("correct", False))
    if out.get("max_abs_err") is not None:
        res.max_abs_err = float(out["max_abs_err"])
    res.eager_ms = float(out.get("eager_ms", 0.0))
    res.kernel_ms = float(out.get("kernel_ms", 0.0))
    res.speedup = float(out.get("speedup", 0.0))
    res.fast_1 = bool(res.correct and res.speedup > 1.0)
    res.error = str(out.get("error", ""))
    res.reward = compute_reward(res)
    return res


def build_prompt(problem: KernelProblem) -> list[dict[str, str]]:
    """Build the standardized chat prompt for Inkling-2-Mini kernel generation."""
    if problem.mode == "module":
        sys_msg = (
            "You are an expert NVIDIA Hopper (H100/H200 SM90) GPU kernel engineer. "
            "Given a PyTorch `nn.Module` (`class Model`), replace its slow operations with "
            "a custom, high-throughput `@triton.jit` kernel (or inline CUDA C++ `load_inline` "
            "kernel) inside `class ModelNew(nn.Module)`. "
            "Rules: keep the exact same `__init__` signature, parameter/submodule names (so "
            "`state_dict` matches), output shapes, and dtypes as `Model`; do not use "
            "`torch.compile`; return a single fenced ```python``` code block containing all "
            "imports, your custom GPU kernel, and `class ModelNew(nn.Module)`."
        )
        user_msg = (
            f"## Task: {problem.title} (`{problem.problem_id}`)\n"
            f"{problem.description}\n\n"
            f"Write a fast, fused **Triton** (`@triton.jit`) or **CUDA C++** (`load_inline`) "
            f"implementation inside `class ModelNew(nn.Module)` that beats PyTorch eager mode.\n"
            f"Tolerance: rtol={problem.rtol}, atol={problem.atol}.\n\n"
            f"### Reference PyTorch Module\n"
            f"```python\n{problem.reference_code.strip()}\n```\n\n"
            f"Output a single ```python``` block defining `class ModelNew(nn.Module)`."
        )
        return [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]

    lang_hint = (
        "Write a fast, memory-coalesced **Triton** kernel (`import triton`, `import triton.language as tl`, "
        "`@triton.jit`) launched inside `def kernel_fn(...)`."
        if problem.target_lang == "triton"
        else "Write a fast **CUDA C++** kernel compiled with `torch.utils.cpp_extension.load_inline` "
        "(or a high-throughput `@triton.jit` kernel if cleaner) invoked inside `def kernel_fn(...)`."
    )
    sys_msg = (
        "You are an expert NVIDIA Hopper (H100/H200 SM90) GPU kernel engineer. "
        "Given a PyTorch reference operator, write a self-contained, numerically accurate, "
        "high-throughput custom GPU kernel that beats PyTorch eager execution. "
        "Rules: define `def kernel_fn(...)` with the exact same signature, output shapes, and dtypes "
        "as `reference_fn`; do not call `torch.compile` or `reference_fn`; return a single fenced "
        "```python``` code block containing all imports, the custom kernel, and `kernel_fn`."
    )
    user_msg = (
        f"## Task: {problem.title} (`{problem.problem_id}`)\n"
        f"{problem.description}\n\n"
        f"{lang_hint}\n"
        f"Tolerance: rtol={problem.rtol}, atol={problem.atol}.\n\n"
        f"### Reference PyTorch Implementation\n"
        f"```python\n{problem.reference_code.strip()}\n```\n\n"
        f"Output a single ```python``` block implementing `kernel_fn`."
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]
