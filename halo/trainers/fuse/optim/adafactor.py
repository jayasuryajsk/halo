"""Sharded, factored Adafactor with stochastic BF16 rounding.

Why this optimizer: AdamW keeps 8 bytes of state per parameter plus a 4-byte
FP32 master copy. Adafactor keeps one running average per row and one per
column of each matrix (~0 bytes per parameter), and stochastic rounding lets
BF16 weights absorb updates smaller than one BF16 step without an FP32 copy.

FuSE updates a layer as a set of *pieces*: each worker owns a slice of every
stacked expert tensor (split on the leading axis) and some whole tensors.
Factored statistics are per leading index, so the split is exact. The
update-RMS clip is per tensor, so the engine first collects each piece's
normalised square sum (:meth:`ShardedAdafactor.stats`), combines them per
tensor, then calls :meth:`ShardedAdafactor.apply` with the shared scale.

A piece is identified by ``(owner_key, start)`` where ``owner_key`` names the
tensor (``(layer, name)``) and ``start`` is the first leading index of the
slice (0 for whole tensors). State can be gathered into whole-tensor form for
checkpoints and re-split for any number of workers.
"""

from __future__ import annotations

from typing import Any

import torch

from . import rsi_kernels, triton_kernels

PieceKey = tuple[Any, int]


def stochastic_round_to_bf16(value: torch.Tensor) -> torch.Tensor:
    """Round FP32 to BF16 so the expected value is preserved.

    Round-to-nearest drops any update below half a BF16 step, which at
    fine-tuning learning rates erases most per-element updates. Adding uniform
    noise to the 16 discarded bits before truncating keeps every update in
    expectation.
    """
    bits = value.float().contiguous().view(torch.int32)
    noise = torch.randint_like(bits, 0, 1 << 16)
    return ((bits + noise) & -65536).view(torch.float32).to(torch.bfloat16)


class ShardedAdafactor:
    def __init__(self, lr: float, weight_decay: float = 0.0, eps: float = 1e-30,
                 update_clip: float = 1.0, stochastic_rounding: bool = True,
                 use_triton: bool = True, decay_rate: float = 0.8,
                 chunk: int = 64) -> None:
        self.lr = lr
        self.weight_decay = weight_decay
        self.eps = eps
        self.update_clip = update_clip
        self.stochastic_rounding = stochastic_rounding
        self.use_triton = use_triton
        self.decay_rate = decay_rate
        self.chunk = chunk
        self.state: dict[PieceKey, dict[str, Any]] = {}

    # --------------------------------------------------------------- update
    def _triton(self, g: torch.Tensor) -> bool:
        return (self.use_triton and g.ndim >= 2 and g.is_cuda and triton_kernels.available())

    def _init_state(self, g: torch.Tensor) -> dict[str, Any]:
        if g.ndim >= 2:
            return {"step": 0,
                    "vr": torch.zeros(g.shape[:-1], dtype=torch.float32, device=g.device),
                    "vc": torch.zeros(g.shape[:-2] + (g.shape[-1],), dtype=torch.float32, device=g.device)}
        return {"step": 0, "v": torch.zeros_like(g, dtype=torch.float32)}

    def _slice_step(self, g: torch.Tensor) -> int:
        # Cap per-slice FP32 scratch at ~128 MiB (32M elems) so large 3-D MoE tensors
        # (e.g. [128, 2816, 2048]) never spike GiBs of temporary VRAM in stats/apply.
        per_row = max(1, g[0].numel())
        return max(1, min(self.chunk, (32 * 1024 * 1024) // per_row))

    def _slices(self, g: torch.Tensor):
        if g.ndim >= 3:
            step = self._slice_step(g)
            for start in range(0, g.shape[0], step):
                yield slice(start, min(start + step, g.shape[0]))
        else:
            yield slice(None)

    def _denom(self, vr: torch.Tensor, vc: torch.Tensor) -> torch.Tensor:
        vr_n = vr / (vr.mean(dim=-1, keepdim=True) + self.eps)
        return (vr_n.unsqueeze(-1) * vc.unsqueeze(-2)).sqrt_().add_(self.eps)

    @torch.no_grad()
    def stats(self, key: PieceKey, g: torch.Tensor) -> float:
        """Update the second-moment statistics for one piece in place and return
        the sum of squared normalised updates (for the per-tensor RMS clip)."""
        return float(self.stats_tensor(key, g))

    @torch.no_grad()
    def stats_tensor(
        self,
        key: PieceKey,
        g: torch.Tensor,
        *,
        grad_scale: float = 1.0,
        precomputed_rc: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Like :meth:`stats` but returns a float64 scalar on ``g``'s device, so
        callers can batch the host transfer (one sync per layer, not per piece)."""
        state = self.state.get(key)
        if state is None:
            state = self.state[key] = self._init_state(g)
        state["step"] += 1
        beta2 = 1.0 - state["step"] ** -self.decay_rate
        eps = self.eps
        if g.ndim >= 2:
            vr, vc = state["vr"], state["vc"]
            if self._triton(g) and rsi_kernels.enabled() and vr.is_contiguous() and vc.is_contiguous():
                gc = g.contiguous()
                if precomputed_rc is not None:
                    raw_mr, raw_mc = precomputed_rc
                    gs2 = float(grad_scale) * float(grad_scale)
                    vr.mul_(beta2).add_(raw_mr, alpha=(1.0 - beta2) * gs2).add_((1.0 - beta2) * eps)
                    vc.mul_(beta2).add_(raw_mc, alpha=(1.0 - beta2) * gs2).add_((1.0 - beta2) * eps)
                else:
                    rsi_kernels.update_vr_vc_ema_(gc, vr, vc, beta2, eps, grad_scale=grad_scale)
                return rsi_kernels.normalized_square_sum_rsi(gc, vr, vc, eps, grad_scale=grad_scale).double()
            for sl in self._slices(g):
                g2 = g[sl].to(dtype=torch.float32, copy=True)
                if grad_scale != 1.0:
                    g2.mul_(grad_scale)
                g2.square_().add_(eps)
                vr[sl].mul_(beta2).add_(g2.mean(dim=-1), alpha=1 - beta2)
                vc[sl].mul_(beta2).add_(g2.mean(dim=-2), alpha=1 - beta2)
                del g2
            if self._triton(g) and grad_scale == 1.0:
                return triton_kernels.normalized_square_sum(g.contiguous(), vr, vc, eps).double()
            total = torch.zeros((), dtype=torch.float64, device=g.device)
            for sl in self._slices(g):
                gs = g[sl].float() if grad_scale == 1.0 else g[sl].float().mul_(grad_scale)
                u = gs / self._denom(vr[sl], vc[sl])
                total += u.double().square().sum()
            return total
        gf = g.float() if grad_scale == 1.0 else g.float().mul_(grad_scale)
        v = state["v"].mul_(beta2).add_(gf.square().add_(eps), alpha=1 - beta2)
        return (gf / (v.sqrt() + eps)).double().square().sum()

    @torch.no_grad()
    def stats_tensor_sparse(
        self,
        key: PieceKey,
        g: torch.Tensor,
        active_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Exact sparse-expert Adafactor second-moment update on leading-axis ``active_indices``.

        Inactive experts (whose gradient is identically 0) still decay their tiny 1-D
        ``vr``/``vc`` statistics by ``beta2`` (+ ``(1 - beta2) * eps``) so multi-step
        training remains 100% bit-exact with dense :meth:`stats_tensor`.
        """
        state = self.state.get(key)
        if state is None:
            state = self.state[key] = self._init_state(g)
        state["step"] += 1
        beta2 = 1.0 - state["step"] ** -self.decay_rate
        eps = self.eps
        vr, vc = state["vr"], state["vc"]
        idx = active_indices.to(device=g.device, dtype=torch.long)
        # Decay all experts' 1-D row/col stats first (handles inactive experts exactly with g == 0)
        vr.mul_(beta2).add_(eps * (1.0 - beta2))
        vc.mul_(beta2).add_(eps * (1.0 - beta2))
        if idx.numel() == 0:
            return torch.zeros((), dtype=torch.float64, device=g.device)
        step = self._slice_step(g)
        total = torch.zeros((), dtype=torch.float64, device=g.device)
        for start in range(0, idx.numel(), step):
            sub = idx[start : start + step]
            g_act = g.index_select(0, sub).float()
            g2 = g_act.square()
            vr.index_add_(0, sub, g2.mean(dim=-1) * (1.0 - beta2))
            vc.index_add_(0, sub, g2.mean(dim=-2) * (1.0 - beta2))
            del g2
            denom = self._denom(vr.index_select(0, sub), vc.index_select(0, sub))
            u = g_act.div_(denom)
            total += u.double().square_().sum()
            del g_act, denom
        return total

    def clip_scale(self, square_sum: float, numel: int) -> float:
        """Update-RMS clip factor for a whole tensor (>= 1)."""
        rms = (square_sum / max(1, numel)) ** 0.5 + self.eps
        return max(1.0, rms / self.update_clip)

    @torch.no_grad()
    def compute_update(
        self,
        key: PieceKey,
        g: torch.Tensor,
        scale: float,
        active_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute normalised update ``u`` (for applying to a host master directly)."""
        state = self.state[key]
        if g.ndim >= 2:
            if active_indices is not None:
                idx = active_indices.to(device=g.device, dtype=torch.long)
                g_act = g.index_select(0, idx).float()
                vr = state["vr"].index_select(0, idx)
                vc = state["vc"].index_select(0, idx)
                return g_act / self._denom(vr, vc) / scale
            return g.float() / self._denom(state["vr"], state["vc"]) / scale
        return g.float() / (state["v"].sqrt() + self.eps) / scale

    @torch.no_grad()
    def write_update(self, p: torch.Tensor, u: torch.Tensor, lr: float | None = None) -> None:
        """Apply a precomputed update ``u`` to parameter ``p`` in place."""
        lr = self.lr if lr is None else lr
        sr = self.stochastic_rounding and p.dtype == torch.bfloat16
        self._write(p, u.to(device=p.device, dtype=torch.float32), lr, sr)

    @torch.no_grad()
    def apply_sparse(
        self,
        key: PieceKey,
        p: torch.Tensor,
        g: torch.Tensor,
        scale: float,
        active_indices: torch.Tensor,
        lr: float | None = None,
    ) -> None:
        """Apply Adafactor update only to ``active_indices`` along axis 0 of ``p``."""
        idx = active_indices.to(device=p.device, dtype=torch.long)
        if idx.numel() == 0:
            return
        lr = self.lr if lr is None else lr
        sr = self.stochastic_rounding and p.dtype == torch.bfloat16
        step = self._slice_step(g)
        for start in range(0, idx.numel(), step):
            sub = idx[start : start + step]
            u = self.compute_update(key, g, scale, active_indices=sub)
            p_act = p.index_select(0, sub)
            self._write(p_act, u, lr, sr)
            p.index_copy_(0, sub, p_act)
            del u, p_act

    @torch.no_grad()
    def apply(self, key: PieceKey, p: torch.Tensor, g: torch.Tensor, scale: float,
              lr: float | None = None, *, grad_scale: float = 1.0) -> None:
        """Apply the update for one piece to parameter view ``p`` in place."""
        lr = self.lr if lr is None else lr
        state = self.state[key]
        sr = self.stochastic_rounding and p.dtype == torch.bfloat16
        if g.ndim >= 2 and self._triton(g) and p.is_contiguous():
            gc = g.contiguous()
            if (
                rsi_kernels.rsi_version() >= 3
                and state["vr"].is_contiguous()
                and state["vc"].is_contiguous()
                and rsi_kernels.apply_factored_update_rsi_v3_(
                    p, gc, state["vr"], state["vc"], scale,
                    lr, self.weight_decay, 0.0, self.eps, stochastic=sr,
                    grad_scale=grad_scale,
                )
            ):
                return
            if grad_scale == 1.0:
                scale_t = torch.full((), scale, dtype=torch.float32, device=g.device)  # no host sync
                if (
                    rsi_kernels.rsi_version() == 2
                    and state["vr"].is_contiguous()
                    and state["vc"].is_contiguous()
                    and rsi_kernels.apply_factored_update_rsi_v2_(
                        p, gc, state["vr"], state["vc"], scale_t,
                        lr, self.weight_decay, 0.0, self.eps, stochastic=sr,
                    )
                ):
                    return
                triton_kernels.apply_factored_update_(p, gc, state["vr"], state["vc"], scale_t,
                                                      lr, self.weight_decay, 0.0, self.eps, stochastic=sr)
                return
        if g.ndim >= 2:
            eff_inv = grad_scale / scale
            for sl in self._slices(g):
                u = (g[sl].float() / self._denom(state["vr"][sl], state["vc"][sl])).mul_(eff_inv)
                self._write(p[sl], u, lr, sr)
        else:
            u = (g.float() / (state["v"].sqrt() + self.eps)).mul_(grad_scale / scale)
            self._write(p, u, lr, sr)

    def _write(self, p: torch.Tensor, u: torch.Tensor, lr: float, sr: bool) -> None:
        pre = 1.0 - lr * self.weight_decay
        if sr:
            p.copy_(stochastic_round_to_bf16(p.float() * pre - u * lr))
        elif p.dtype == torch.float32:
            p.mul_(pre).add_(u, alpha=-lr)
        else:
            if pre != 1.0:
                p.mul_(pre)
            p.add_((u * -lr).to(p.dtype))

    # ----------------------------------------------------------- persistence
    def gathered_state(self) -> dict[Any, dict[str, Any]]:
        """Whole-tensor state on CPU, independent of how pieces were split."""
        groups: dict[Any, list[tuple[int, dict[str, Any]]]] = {}
        for (owner_key, start), state in self.state.items():
            groups.setdefault(owner_key, []).append((start, state))
        out: dict[Any, dict[str, Any]] = {}
        for owner_key, pieces in groups.items():
            pieces.sort(key=lambda item: item[0])
            steps = {state["step"] for _, state in pieces}
            if len(steps) != 1:
                raise RuntimeError(f"pieces of {owner_key} disagree on step count: {steps}")
            merged: dict[str, Any] = {"step": steps.pop()}
            for name in ("vr", "vc", "v"):
                if name in pieces[0][1]:
                    parts = [state[name].detach().cpu() for _, state in pieces]
                    merged[name] = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            out[owner_key] = merged
        return out

    def load_piece(self, key: PieceKey, whole: dict[str, Any], rows: slice | None,
                   device: torch.device) -> None:
        """Install one piece's state cut from whole-tensor state ``whole``."""
        state: dict[str, Any] = {"step": int(whole["step"])}
        for name in ("vr", "vc", "v"):
            if name in whole:
                tensor = whole[name]
                if rows is not None:
                    tensor = tensor[rows]
                state[name] = tensor.to(device=device, dtype=torch.float32).clone()
        self.state[key] = state
