"""Expert parallelism: each worker keeps a fixed share of every MoE layer's
experts; tokens move to the experts instead of experts moving to the tokens.

In data-parallel mode every worker streams every expert of every layer from
host RAM, which makes large MoE models transfer-bound. Here a worker's slot
holds only its own expert rows (``placement``), so the per-layer upload
shrinks to the non-expert weights plus ``1/n`` of the experts. Attention,
router and shared experts stay data-parallel.

The routed-expert call of a MoE block becomes a collective. Every worker:

1. routes its tokens locally (the router is replicated),
2. sends each ``(token, expert)`` assignment to the expert's owner,
3. as an owner, runs its experts on everything it received,
4. sends the outputs back and combines them with the routing weights.

The backward pass reverses the exchange inside a custom autograd function,
so the owner ends up with the gradient of its experts summed over every
worker's tokens: no gradient exchange is needed for expert rows, and the
routing-weight and input gradients flow back to each sender's own graph.

Workers are threads of one process, so the exchange is a barrier over
tensors already copied to the destination device. Every worker must make
the same sequence of expert calls (same chunk count per step); a worker with
fewer chunks joins the extra rounds with no tokens (forward only).
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

#: Attribute marking a patched experts module: ``(ExpertParallel, worker)``.
_EP_ATTR = "_fuse_ep"


def find_expert_modules(module: nn.Module) -> dict[str, tuple[nn.Module, list[str]]]:
    """Routed-expert modules inside ``module``: name -> (module, stacked param names).

    A routed-experts module has an integer ``num_experts`` and parameters
    whose leading dimension is that count (``gate_up_proj``, ``down_proj``).
    Shared experts (dense MLPs) never match.
    """
    found: dict[str, tuple[nn.Module, list[str]]] = {}
    for name, sub in module.named_modules():
        count = getattr(sub, "num_experts", None)
        if not isinstance(count, int) or count < 1 or "shared" in name:
            continue
        stacked = [p for p, value in sub.named_parameters(recurse=False)
                   if value.ndim >= 3 and value.shape[0] == count]
        if stacked and len(stacked) == len(list(sub.parameters(recurse=False))):
            found[name] = (sub, stacked)
    return found


def expert_ranges(n_experts: int, n_workers: int) -> list[slice]:
    """Contiguous expert ranges per worker (the same split the update plan uses)."""
    bounds = torch.tensor_split(torch.arange(n_experts), n_workers)
    return [slice(int(b[0]), int(b[-1]) + 1) if b.numel() else slice(0, 0) for b in bounds]


def sharded_rows(module: nn.Module, worker: int, n_workers: int) -> dict[str, slice]:
    """State-dict names of ``module``'s expert stacks -> this worker's rows."""
    rows: dict[str, slice] = {}
    for prefix, (sub, names) in find_expert_modules(module).items():
        mine = expert_ranges(sub.num_experts, n_workers)[worker]
        for name in names:
            rows[f"{prefix}.{name}" if prefix else name] = mine
    return rows


class Rendezvous:
    """All-to-all hand-off between worker threads: everyone posts, everyone reads."""

    def __init__(self, n: int) -> None:
        self.n = n
        # A generous timeout turns a lost peer (a bug) into an error, not a hang.
        self.barrier = threading.Barrier(n, timeout=float(os.environ.get("FUSE_EP_TIMEOUT", 1800)))
        self.posts: list[Any] = [None] * n

    def exchange(self, worker: int, item: Any) -> list[Any]:
        self.posts[worker] = item
        self.barrier.wait()
        out = list(self.posts)
        self.barrier.wait()  # nobody overwrites a post before everyone has read it
        return out

    def abort(self) -> None:
        self.barrier.abort()

    def reset(self) -> None:
        self.barrier.reset()
        self.posts = [None] * self.n


@dataclass
class _OwnerGraph:
    leaf: torch.Tensor
    output: torch.Tensor
    counts: list[int]


class ExpertParallel:
    """Shared state of one engine's expert-parallel exchange."""

    def __init__(self, devices: list[torch.device]) -> None:
        self.devices = devices
        self.n = len(devices)
        self.rendezvous = Rendezvous(self.n)
        self.calls = [0] * self.n
        self.graphs: list[dict[int, _OwnerGraph]] = [{} for _ in range(self.n)]
        self.is_cuda = devices[0].type == "cuda"

    def reset(self) -> None:
        self.rendezvous.reset()
        self.calls = [0] * self.n
        for graphs in self.graphs:
            graphs.clear()

    def abort(self) -> None:
        self.rendezvous.abort()

    def attach(self, module: nn.Module, worker: int) -> None:
        """Route ``module``'s routed-expert calls (a slot's layer) through the exchange.

        The slot's expert stacks already hold only this worker's rows; their
        ``num_experts`` becomes the local count so the stock forward runs them
        with local expert ids.
        """
        for _, (sub, names) in find_expert_modules_local(module).items():
            if "_fuse_local_forward" not in sub.__dict__:
                sub._fuse_global_experts = int(sub.num_experts)
                sub._fuse_local_forward = sub.forward
                sub.forward = _make_forward(sub)
            sub.num_experts = int(getattr(sub, names[0]).shape[0])
            setattr(sub, _EP_ATTR, (self, worker))

    def owner_ranges(self, global_experts: int) -> list[slice]:
        return expert_ranges(global_experts, self.n)

    def _settle(self, worker: int) -> None:
        """Make this worker's queued copies visible to other threads' devices."""
        if self.is_cuda:
            torch.cuda.current_stream(self.devices[worker]).synchronize()

    # ------------------------------------------------------------- idle rounds
    @torch.no_grad()
    def idle_round(self, worker: int, layer_module: nn.Module) -> None:
        """Join one forward exchange per expert module of ``layer_module`` with
        no tokens of its own (this worker has fewer chunks than its peers).

        The worker still serves its experts to the others. No-grad only.
        """
        for _, (sub, _names) in find_expert_modules_local(layer_module).items():
            self.calls[worker] += 1
            received = self.rendezvous.exchange(worker, [None] * self.n)
            mine = [received[s][worker] for s in range(self.n)]
            outputs = _run_owner(sub, mine, self.devices[worker], train=False)[0]
            back = [None if out is None else out.to(self.devices[s]) for s, out in enumerate(outputs)]
            self._settle(worker)
            self.rendezvous.exchange(worker, back)


def find_expert_modules_local(module: nn.Module) -> dict[str, tuple[nn.Module, list[str]]]:
    """Like :func:`find_expert_modules` for a slot whose stacks were already
    cut to local rows (``num_experts`` may still hold the global count)."""
    found: dict[str, tuple[nn.Module, list[str]]] = {}
    for name, sub in module.named_modules():
        if getattr(sub, _EP_ATTR, None) is not None or "_fuse_local_forward" in sub.__dict__:
            names = [p for p, v in sub.named_parameters(recurse=False) if v.ndim >= 3]
            found[name] = (sub, names)
            continue
        count = getattr(sub, "num_experts", None)
        if not isinstance(count, int) or count < 1 or "shared" in name:
            continue
        params = list(sub.named_parameters(recurse=False))
        stacked = [p for p, v in params if v.ndim >= 3]
        if stacked and len(stacked) == len(params):
            found[name] = (sub, stacked)
    return found


def _make_forward(module: nn.Module):
    def forward(hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        ep, worker = getattr(module, _EP_ATTR)
        params = tuple(module.parameters(recurse=False))
        if torch.is_grad_enabled():
            return _ExpertExchange.apply(ep, worker, module, hidden_states, top_k_weights,
                                         top_k_index, *params)
        with torch.no_grad():
            return _forward_exchange(ep, worker, module, hidden_states, top_k_weights,
                                     top_k_index, train=False)[0]
    return forward


def _forward_exchange(ep: ExpertParallel, worker: int, module: nn.Module, hidden: torch.Tensor,
                      weights: torch.Tensor, index: torch.Tensor, train: bool):
    """Send assignments to owners, serve own experts, combine. Returns
    ``(output, routes, outputs_from_owners, call_id)``."""
    device = ep.devices[worker]
    ranges = ep.owner_ranges(module._fuse_global_experts)
    call_id = ep.calls[worker]
    ep.calls[worker] += 1
    routes = []  # per owner: (token rows, top-k slots)
    sends = []
    for owner, rows in enumerate(ranges):
        hit = (index >= rows.start) & (index < rows.stop)
        token, slot = hit.nonzero(as_tuple=True)
        routes.append((token, slot))
        if token.numel() == 0:
            sends.append(None)
            continue
        local = (index[token, slot] - rows.start).to(ep.devices[owner])
        sends.append((hidden[token].to(ep.devices[owner]), local))
    ep._settle(worker)
    received = ep.rendezvous.exchange(worker, sends)
    mine = [received[s][worker] for s in range(ep.n)]
    outputs, graph = _run_owner(module, mine, device, train)
    if graph is not None:
        ep.graphs[worker][call_id] = graph
    back = [None if out is None else out.to(ep.devices[s]) for s, out in enumerate(outputs)]
    ep._settle(worker)
    returned = ep.rendezvous.exchange(worker, back)
    from_owners = [returned[o][worker] for o in range(ep.n)]
    combined = torch.zeros_like(hidden)
    for (token, slot), y in zip(routes, from_owners, strict=True):
        if y is None:
            continue
        combined.index_add_(0, token, (y * weights[token, slot, None]).to(combined.dtype))
    return combined, routes, from_owners, call_id


def _run_owner(module: nn.Module, received: list, device: torch.device, train: bool):
    """Run this worker's experts on every sender's assignments.

    Returns per-sender outputs and, when training, the graph for backward.
    """
    counts = [0 if item is None else int(item[0].shape[0]) for item in received]
    total = sum(counts)
    if total == 0:
        return [None] * len(received), None
    x = torch.cat([item[0] for item in received if item is not None])
    ids = torch.cat([item[1] for item in received if item is not None]).unsqueeze(1)
    ones = torch.ones(ids.shape, dtype=x.dtype, device=device)
    if train:
        with torch.enable_grad():
            leaf = x.detach().requires_grad_(True)
            y = module._fuse_local_forward(leaf, ids, ones)
        graph = _OwnerGraph(leaf, y, counts)
        out = y.detach()
    else:
        out = module._fuse_local_forward(x, ids, ones)
        graph = None
    pieces = list(torch.split(out, counts))
    return [None if c == 0 else p for c, p in zip(counts, pieces, strict=True)], graph


class _ExpertExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ep, worker, module, hidden, weights, index, *params):
        combined, routes, from_owners, call_id = _forward_exchange(
            ep, worker, module, hidden, weights, index, train=True)
        ctx.ep, ctx.worker, ctx.module, ctx.call_id = ep, worker, module, call_id
        ctx.routes, ctx.from_owners = routes, from_owners
        ctx.save_for_backward(weights)
        ctx.hidden_shape, ctx.hidden_dtype = hidden.shape, hidden.dtype
        ctx.n_params = len(params)
        return combined

    @staticmethod
    def backward(ctx, grad_out):
        ep, worker = ctx.ep, ctx.worker
        (weights,) = ctx.saved_tensors
        device = ep.devices[worker]
        grad_w = torch.zeros_like(weights)
        sends = []
        for owner, ((token, slot), y) in enumerate(zip(ctx.routes, ctx.from_owners, strict=True)):
            if y is None:
                sends.append(None)
                continue
            g = grad_out[token].float()
            grad_w[token, slot] = (g * y.float()).sum(-1).to(grad_w.dtype)
            gy = (g * weights[token, slot, None].float()).to(y.dtype)
            sends.append(gy.to(ep.devices[owner]))
        ep._settle(worker)
        received = ep.rendezvous.exchange(worker, sends)
        mine = [received[s][worker] for s in range(ep.n)]
        graph = ep.graphs[worker].pop(ctx.call_id, None)
        params = tuple(ctx.module.parameters(recurse=False))
        grad_params: tuple = (None,) * ctx.n_params
        back = [None] * ep.n
        if graph is not None:
            upstream = torch.cat([g for g in mine if g is not None])
            grads = torch.autograd.grad(graph.output, (graph.leaf, *params), upstream,
                                        allow_unused=True)
            grad_params = grads[1:]
            for s, piece in enumerate(torch.split(grads[0], graph.counts)):
                if graph.counts[s]:
                    back[s] = piece.to(ep.devices[s])
        ep._settle(worker)
        returned = ep.rendezvous.exchange(worker, back)
        grad_hidden = torch.zeros(ctx.hidden_shape, dtype=ctx.hidden_dtype, device=device)
        for owner, (token, _slot) in enumerate(ctx.routes):
            gx = returned[owner][worker]
            if gx is not None:
                grad_hidden.index_add_(0, token, gx.to(grad_hidden.dtype))
        ctx.routes = ctx.from_owners = None
        return (None, None, None, grad_hidden, grad_w, None, *grad_params)
