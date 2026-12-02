"""Measure what this machine can do: the inputs the cost model needs.

Every figure is measured, not read from a spec sheet:

* dense BF16 GEMM FLOP/s per GPU, and grouped GEMM at MoE shapes;
* host->GPU and GPU->host bandwidth from pinned memory, each GPU alone and all
  at once (shared host memory or root ports show up as the difference);
* the GPU->GPU matrix (direct peer access or staged through the host) and the
  per-GPU send rate when every GPU sends to every other at once (all-to-all);
* VRAM, host RAM, NUMA node per GPU, disk write speed.

``probe()`` returns a plain dict (JSON-able); ``to_hardware`` turns it into the
cost model's :class:`~fuse.tune.cost.Hardware`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
import threading
import time
from collections.abc import Callable
from typing import Any

import torch

from .cost import GB, Hardware


def _timed(fn: Callable[[], None], devices: list[torch.device], repeats: int) -> float:
    fn()
    for d in devices:
        torch.cuda.synchronize(d)
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    for d in devices:
        torch.cuda.synchronize(d)
    return (time.perf_counter() - start) / repeats


def _parallel(fns: list[Callable[[], float]]) -> list[float]:
    out = [0.0] * len(fns)

    def run(i: int) -> None:
        out[i] = fns[i]()

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(fns))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


# ------------------------------------------------------------------ compute
def gemm_flops(device: torch.device, size: int = 8192, repeats: int = 10) -> float:
    a = torch.randn(size, size, dtype=torch.bfloat16, device=device)
    b = torch.randn(size, size, dtype=torch.bfloat16, device=device)
    seconds = _timed(lambda: torch.mm(a, b), [device], repeats)
    return 2 * size**3 / seconds


def grouped_flops(device: torch.device, experts: int = 64, tokens_per_expert: int = 512,
                  k: int = 4096, n: int = 4096, repeats: int = 10) -> tuple[float, str]:
    """Grouped GEMM FLOP/s at an MoE-like shape, and which path ran."""
    fn = getattr(torch.nn.functional, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
    x = torch.randn(experts * tokens_per_expert, k, dtype=torch.bfloat16, device=device)
    w = torch.randn(experts, k, n, dtype=torch.bfloat16, device=device)
    offs = torch.arange(1, experts + 1, device=device, dtype=torch.int32) * tokens_per_expert
    path = "grouped_mm"
    if fn is not None:
        try:
            fn(x, w, offs=offs)
            torch.cuda.synchronize(device)
        except RuntimeError:
            fn = None
    if fn is None:
        path = "loop"
        xs = x.view(experts, tokens_per_expert, k)

        def call():
            for e in range(experts):
                torch.mm(xs[e], w[e])
    else:
        def call():
            fn(x, w, offs=offs)
    seconds = _timed(call, [device], repeats)
    return 2 * experts * tokens_per_expert * k * n / seconds, path


# ---------------------------------------------------------------- transfers
def host_bandwidth(devices: list[torch.device], gib: float = 1.0, repeats: int = 4) -> dict[str, Any]:
    from ..weights.store import PinnedBuffer

    nbytes = int(gib * 2**30)
    hosts = [PinnedBuffer(nbytes, pin=True) for _ in devices]
    gpus = [torch.empty(nbytes, dtype=torch.uint8, device=d) for d in devices]

    def rate(i: int, to_gpu: bool) -> float:
        def copy():
            if to_gpu:
                gpus[i].copy_(hosts[i].bytes, non_blocking=True)
            else:
                hosts[i].bytes.copy_(gpus[i], non_blocking=True)
        return nbytes / _timed(copy, [devices[i]], repeats)

    out: dict[str, Any] = {"pinned": all(h.pinned for h in hosts)}
    for name, to_gpu in (("h2d", True), ("d2h", False)):
        out[f"{name}_alone_bps"] = [rate(i, to_gpu) for i in range(len(devices))]
        out[f"{name}_all_bps"] = _parallel([lambda i=i, t=to_gpu: rate(i, t)
                                            for i in range(len(devices))])
    for h in hosts:
        h.release()
    return out


def p2p(devices: list[torch.device], gib: float = 0.5, repeats: int = 4) -> dict[str, Any]:
    """Pairwise GPU->GPU rate, peer-access flags, and the per-GPU send rate when
    every GPU sends to every other at once (what an all-to-all sees)."""
    n = len(devices)
    nbytes = int(gib * 2**30)
    src = [torch.empty(nbytes, dtype=torch.uint8, device=d) for d in devices]
    dst = [[torch.empty(nbytes // max(1, n - 1), dtype=torch.uint8, device=devices[j])
            for j in range(n)] for _ in range(n)]
    peer = [[i == j or torch.cuda.can_device_access_peer(devices[i], devices[j]) for j in range(n)]
            for i in range(n)]
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                part = dst[i][j].numel()
                matrix[i][j] = part / _timed(lambda i=i, j=j, part=part:
                                             dst[i][j].copy_(src[i][:part], non_blocking=True),
                                             [devices[i], devices[j]], repeats)

    def send_all(i: int) -> float:
        def go():
            for j in range(n):
                if j != i:
                    part = dst[i][j].numel()
                    dst[i][j].copy_(src[i][:part], non_blocking=True)
        sent = sum(dst[i][j].numel() for j in range(n) if j != i)
        return sent / _timed(go, devices, repeats)

    all_to_all = _parallel([lambda i=i: send_all(i) for i in range(n)]) if n > 1 else []
    return {"peer_access": peer, "matrix_bps": matrix, "all_to_all_send_bps": all_to_all}


# ------------------------------------------------------------------- system
def numa_node(device: torch.device) -> int | None:
    props = torch.cuda.get_device_properties(device)
    bus = getattr(props, "pci_bus_id", None)
    if bus is None:
        return None
    address = (f"{getattr(props, 'pci_domain_id', 0):04x}:{bus:02x}:"
               f"{getattr(props, 'pci_device_id', 0):02x}.0")
    try:
        with open(f"/sys/bus/pci/devices/{address}/numa_node") as handle:
            return int(handle.read())
    except OSError:
        return None


def host_ram() -> dict[str, float]:
    info = {}
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                key, value = line.split(":", 1)
                if key in ("MemTotal", "MemAvailable"):
                    info[key] = float(value.split()[0]) * 1024
    except OSError:
        pass
    total = info.get("MemTotal", 0.0)
    avail = info.get("MemAvailable", 0.0)
    if total == 0.0 and hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if page_size > 0 and phys_pages > 0:
                total = float(page_size * phys_pages)
        except (OSError, ValueError):
            pass
    return {"total_bytes": total, "available_bytes": avail}


def disk_write_bps(path: str | None = None, gib: float = 1.0) -> float:
    block = os.urandom(64 * 2**20)
    blocks = max(1, int(gib * 2**30 // len(block)))
    with tempfile.NamedTemporaryFile(dir=path, delete=True) as handle:
        start = time.perf_counter()
        for _ in range(blocks):
            handle.write(block)
        handle.flush()
        os.fsync(handle.fileno())
        return blocks * len(block) / (time.perf_counter() - start)


def fingerprint(result: dict[str, Any]) -> str:
    key = {k: result.get(k) for k in ("gpus", "driver", "torch", "ram_total_gb", "peer_access")}
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]


# --------------------------------------------------------------------- main
def probe(devices: list[torch.device] | None = None, *, disk_path: str | None = None,
          quick: bool = False) -> dict[str, Any]:
    ram = host_ram()
    result: dict[str, Any] = {
        "host": platform.node(), "torch": torch.__version__,
        "ram_total_gb": round(ram["total_bytes"] / GB, 1),
        "ram_available_gb": round(ram["available_bytes"] / GB, 1),
        "cpus": os.cpu_count(),
    }
    if devices is None:
        devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())] \
            if torch.cuda.is_available() else []
    repeats = 2 if quick else 4
    if devices:
        result["driver"] = torch.version.cuda
        result["gpus"] = [torch.cuda.get_device_name(d) for d in devices]
        result["capability"] = [list(torch.cuda.get_device_capability(d)) for d in devices]
        result["vram_bytes"] = [torch.cuda.get_device_properties(d).total_memory for d in devices]
        result["numa_node"] = [numa_node(d) for d in devices]
        size = 4096 if quick else 8192
        result["gemm_flops"] = [gemm_flops(d, size, repeats * 2) for d in devices]
        grouped, path = grouped_flops(devices[0], repeats=repeats * 2)
        result["grouped_flops"], result["grouped_path"] = grouped, path
        result.update(host_bandwidth(devices, 0.5 if quick else 1.0, repeats))
        result.update(p2p(devices, 0.25 if quick else 0.5, repeats))
    result["disk_write_bps"] = disk_write_bps(disk_path, 0.25 if quick else 1.0)
    result["fingerprint"] = fingerprint(result)
    return result


def to_hardware(result: dict[str, Any], usd_per_hour: float = 0.0) -> Hardware:
    """The cost model's view: worst GPU for every per-GPU figure."""
    n = len(result.get("gpus", []))
    if not n:
        raise ValueError("probe found no GPUs")
    p2p_rate = min(result["all_to_all_send_bps"]) if n > 1 else 0.0
    return Hardware(
        name=f"{n}x {result['gpus'][0]}", n_gpus=n,
        vram_bytes=min(result["vram_bytes"]), ram_bytes=result["ram_total_gb"] * GB,
        peak_flops=min(result["gemm_flops"]),
        h2d_bps=min(result["h2d_all_bps"]), d2h_bps=min(result["d2h_all_bps"]),
        p2p_bps=p2p_rate, disk_bps=result["disk_write_bps"], usd_per_hour=usd_per_hour,
        h2d_alone_bps=min(result["h2d_alone_bps"]))


def main(out: str | None = None, disk: str | None = None, quick: bool = False) -> int:
    text = json.dumps(probe(disk_path=disk, quick=quick), indent=2, default=float)
    print(text)
    if out:
        with open(out, "w") as handle:
            handle.write(text)
    return 0
