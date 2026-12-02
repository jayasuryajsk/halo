"""50 held-out GPU kernel optimization problems + 4 real FuSE RSI targets.

All problems are self-contained PyTorch reference operators using realistic
LLM/MoE/optimizer shapes (sized so fused GPU kernels deliver genuine H100
speedups over PyTorch eager) with zero overlap with live kernelbench.com decks
and zero external API keys required.

Splits:
- ``EVAL_PROBLEMS`` (50 ops across 5 categories): held-out evaluation suite for
  ``eval_command`` (compile %, correctness %, fast_1, geomean speedup).
- ``FUSE_RSI_PROBLEMS`` (4 ops): direct mirror of FuSE's real internal hot
  paths in ``halo/trainers/fuse/optim/`` and ``halo/trainers/fuse/weights/fp8.py``,
  used for the closed-loop Gen-1 -> FuSE v1 -> Gen-2 self-improvement step.
"""

from __future__ import annotations

from scripts.ft_inkling.verifier import KernelProblem


def _p(
    pid: str,
    cat: str,
    lang: str,
    title: str,
    desc: str,
    ref: str,
    *,
    rtol: float = 1e-2,
    atol: float = 1e-2,
    split: str = "eval",
) -> KernelProblem:
    return KernelProblem(
        problem_id=pid,
        category=cat,
        target_lang=lang,
        title=title,
        description=desc,
        reference_code=ref.strip(),
        rtol=rtol,
        atol=atol,
        split=split,
    )


# =============================================================================
# 50 HELD-OUT EVALUATION PROBLEMS (5 categories x 10 ops)
# =============================================================================

EVAL_PROBLEMS: list[KernelProblem] = [
    # -------------------------------------------------------------------------
    # Category 1: Fused Norms & Activations (10)
    # -------------------------------------------------------------------------
    _p(
        "norm_01_rmsnorm_residual",
        "norms_activations",
        "triton",
        "Fused Residual Add + RMSNorm",
        "Add residual to x in fp32, apply RMSNorm with weight w and eps=1e-6, return (normed_bf16, updated_residual_bf16).",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4096, 2304), device=device, dtype=torch.bfloat16, generator=g)
    res = torch.randn((4096, 2304), device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn((2304,), device=device, dtype=torch.bfloat16, generator=g)
    return (x, res, w)

def reference_fn(x, res, w):
    h = x.float() + res.float()
    rstd = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    out = (h * rstd * w.float()).to(x.dtype)
    return out, h.to(x.dtype)
""",
    ),
    _p(
        "norm_02_softcapped_swiglu",
        "norms_activations",
        "triton",
        "Softcapped SwiGLU Activation",
        "Compute softcapped SwiGLU: silu(cap * tanh(gate / cap)) * (cap * tanh(up / cap)) with cap=7.0 in fp32, cast to bf16.",
        """
import torch
import torch.nn.functional as F

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    gate = torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g) * 3.0
    up = torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g) * 3.0
    return (gate, up)

def reference_fn(gate, up):
    cap = 7.0
    g = cap * torch.tanh(gate.float() / cap)
    u = cap * torch.tanh(up.float() / cap)
    return (F.silu(g) * u).to(gate.dtype)
""",
    ),
    _p(
        "norm_03_layernorm_gelu",
        "norms_activations",
        "triton",
        "Fused LayerNorm + Tanh-GELU",
        "Apply LayerNorm (weight w, bias b, eps=1e-5) in fp32 followed by approximate tanh GELU, returning bf16.",
        """
import torch
import torch.nn.functional as F

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=g)
    b = torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=g)
    return (x, w, b)

def reference_fn(x, w, b):
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
    y = (xf - mean) * torch.rsqrt(var + 1e-5) * w.float() + b.float()
    return F.gelu(y, approximate="tanh").to(x.dtype)
""",
    ),
    _p(
        "norm_04_geglu_split",
        "norms_activations",
        "triton",
        "Fused Split-Input GEGLU",
        "Split last dim of x [N, 2*D] into (a, b) and return gelu(a, tanh) * b in bf16.",
        """
import torch
import torch.nn.functional as F

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4096, 6144), device=device, dtype=torch.bfloat16, generator=g)
    return (x,)

def reference_fn(x):
    a, b = x.float().chunk(2, dim=-1)
    return (F.gelu(a, approximate="tanh") * b).to(x.dtype)
""",
    ),
    _p(
        "norm_05_dual_rmsnorm",
        "norms_activations",
        "triton",
        "Fused Dual RMSNorm (Q and K Heads)",
        "Apply RMSNorm independently to last dim of q [N, Hq, D] with wq and k [N, Hk, D] with wk in one launch.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((4096, 32, 128), device=device, dtype=torch.bfloat16, generator=g)
    k = torch.randn((4096, 8, 128), device=device, dtype=torch.bfloat16, generator=g)
    wq = torch.randn((128,), device=device, dtype=torch.bfloat16, generator=g)
    wk = torch.randn((128,), device=device, dtype=torch.bfloat16, generator=g)
    return (q, k, wq, wk)

def reference_fn(q, k, wq, wk):
    qf = q.float()
    kf = k.float()
    qn = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * wq.float()).to(q.dtype)
    kn = (kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * wk.float()).to(k.dtype)
    return qn, kn
""",
    ),
    _p(
        "norm_06_l2_clip",
        "norms_activations",
        "cuda",
        "Row-wise L2 Norm Clipping",
        "Clip each row x[i] so its L2 norm does not exceed max_norm=4.0: x * min(1, max_norm / (||x||_2 + 1e-6)).",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((8192, 1024), device=device, dtype=torch.bfloat16, generator=g) * 0.5
    return (x,)

def reference_fn(x):
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    scale = torch.clamp(4.0 / (norm + 1e-6), max=1.0)
    return (xf * scale).to(x.dtype)
""",
    ),
    _p(
        "norm_07_relu_squared_mul",
        "norms_activations",
        "cuda",
        "Fused ReLU-Squared Gated MLP",
        "Compute relu(gate)^2 * up + bias in fp32 and cast to bf16.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    gate = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g)
    up = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g)
    bias = torch.randn((4096,), device=device, dtype=torch.bfloat16, generator=g)
    return (gate, up, bias)

def reference_fn(gate, up, bias):
    r = torch.relu(gate.float())
    return (r * r * up.float() + bias.float()).to(gate.dtype)
""",
    ),
    _p(
        "norm_08_adalayernorm_mod",
        "norms_activations",
        "triton",
        "Fused AdaLN-Zero Modulation",
        "Apply unweighted LayerNorm(x, eps=1e-6) modulated by (1 + scale) + shift where scale, shift are [B, 1, D].",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((16, 512, 1536), device=device, dtype=torch.bfloat16, generator=g)
    scale = torch.randn((16, 1, 1536), device=device, dtype=torch.bfloat16, generator=g) * 0.2
    shift = torch.randn((16, 1, 1536), device=device, dtype=torch.bfloat16, generator=g) * 0.2
    return (x, scale, shift)

def reference_fn(x, scale, shift):
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
    y = (xf - mean) * torch.rsqrt(var + 1e-6)
    return (y * (1.0 + scale.float()) + shift.float()).to(x.dtype)
""",
    ),
    _p(
        "norm_09_groupnorm_silu",
        "norms_activations",
        "triton",
        "Fused GroupNorm + SiLU (32 Groups)",
        "Apply GroupNorm with 32 groups (eps=1e-5, affine weight & bias) to [N, C, L] followed by SiLU.",
        """
import torch
import torch.nn.functional as F

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((16, 512, 256), device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn((512,), device=device, dtype=torch.bfloat16, generator=g)
    b = torch.randn((512,), device=device, dtype=torch.bfloat16, generator=g)
    return (x, w, b)

def reference_fn(x, w, b):
    y = F.group_norm(x.float(), 32, w.float(), b.float(), eps=1e-5)
    return F.silu(y).to(x.dtype)
""",
    ),
    _p(
        "norm_10_rmsnorm_swiglu_fuse",
        "norms_activations",
        "cuda",
        "Fused RMSNorm + Swish Scale + Residual",
        "Compute residual + sigmoid(gate) * RMSNorm(x, w) in a single pass.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4096, 2304), device=device, dtype=torch.bfloat16, generator=g)
    gate = torch.randn((4096, 2304), device=device, dtype=torch.bfloat16, generator=g)
    res = torch.randn((4096, 2304), device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn((2304,), device=device, dtype=torch.bfloat16, generator=g)
    return (x, gate, res, w)

def reference_fn(x, gate, res, w):
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()
    return (res.float() + torch.sigmoid(gate.float()) * normed).to(x.dtype)
""",
    ),
    # -------------------------------------------------------------------------
    # Category 2: Attention Helpers, Convs & Gating (10)
    # -------------------------------------------------------------------------
    _p(
        "attn_01_causal_softcap_softmax",
        "attention_gating",
        "triton",
        "Fused Causal Masked Softcap Softmax",
        "Given scores [B, H, S, S], apply scale=0.0883883476, softcap=50.0*tanh(s/50.0), causal mask (j>i -> -inf), and row-wise softmax.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    scores = torch.randn((4, 16, 512, 512), device=device, dtype=torch.bfloat16, generator=g)
    return (scores,)

def reference_fn(scores):
    S = scores.shape[-1]
    s = 50.0 * torch.tanh((scores.float() * 0.0883883476) / 50.0)
    mask = torch.triu(torch.ones((S, S), device=scores.device, dtype=torch.bool), diagonal=1)
    s = s.masked_fill(mask, float("-inf"))
    return torch.softmax(s, dim=-1).to(scores.dtype)
""",
    ),
    _p(
        "attn_02_rope_1d",
        "attention_gating",
        "triton",
        "Fused Half-Split Rotary Position Embedding (RoPE)",
        "Apply half-split RoPE to q [B, S, H, D] using cos [S, D//2] and sin [S, D//2] in one pass.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((4, 1024, 32, 128), device=device, dtype=torch.bfloat16, generator=g)
    ang = torch.randn((1024, 64), device=device, dtype=torch.float32, generator=g)
    return (q, torch.cos(ang), torch.sin(ang))

def reference_fn(q, cos, sin):
    qf = q.float()
    d2 = qf.shape[-1] // 2
    q1, q2 = qf[..., :d2], qf[..., d2:]
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    o1 = q1 * c - q2 * s
    o2 = q1 * s + q2 * c
    return torch.cat([o1, o2], dim=-1).to(q.dtype)
""",
    ),
    _p(
        "attn_03_sliding_window_softmax",
        "attention_gating",
        "triton",
        "Fused Sliding-Window Causal Softmax (W=128)",
        "Apply sliding-window causal mask (keep i-127 <= j <= i) and row softmax to [B, H, S, S] logits.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((4, 16, 512, 512), device=device, dtype=torch.bfloat16, generator=g)
    return (logits,)

def reference_fn(logits):
    S = logits.shape[-1]
    idx = torch.arange(S, device=logits.device)
    diff = idx[:, None] - idx[None, :]
    valid = (diff >= 0) & (diff < 128)
    s = logits.float().masked_fill(~valid, float("-inf"))
    return torch.softmax(s, dim=-1).to(logits.dtype)
""",
    ),
    _p(
        "attn_04_sink_softmax",
        "attention_gating",
        "triton",
        "Per-Head Attention Sink Softmax",
        "Compute softmax over [logits, sink] where sink is per-head [H] appended as an extra key, then drop the sink weight.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((4, 16, 512, 512), device=device, dtype=torch.bfloat16, generator=g)
    sinks = torch.randn((16,), device=device, dtype=torch.float32, generator=g)
    return (logits, sinks)

def reference_fn(logits, sinks):
    lf = logits.float()
    s_col = sinks.view(1, -1, 1, 1).expand(lf.shape[0], lf.shape[1], lf.shape[2], 1)
    cat = torch.cat([lf, s_col], dim=-1)
    probs = torch.softmax(cat, dim=-1)[..., :-1]
    return probs.to(logits.dtype)
""",
    ),
    _p(
        "attn_05_causal_depthwise_conv1d",
        "attention_gating",
        "triton",
        "Causal Depthwise Short Conv1D (K=4) + SiLU",
        "Compute causal depthwise 1D conv (kernel_size=4) over [B, S, C] with weight [C, 4] and bias [C], followed by SiLU.",
        """
import torch
import torch.nn.functional as F

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4, 2048, 2048), device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn((2048, 4), device=device, dtype=torch.bfloat16, generator=g) * 0.25
    b = torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=g) * 0.1
    return (x, w, b)

def reference_fn(x, w, b):
    xt = x.transpose(1, 2).float()
    xp = F.pad(xt, (3, 0))
    y = F.conv1d(xp, w.float().unsqueeze(1), b.float(), groups=x.shape[-1])
    return F.silu(y).transpose(1, 2).contiguous().to(x.dtype)
""",
    ),
    _p(
        "attn_06_dynamic_causal_conv",
        "attention_gating",
        "triton",
        "Per-Token Dynamic Causal Conv1D (K=4)",
        "For x [B, S, C] and per-token weights w [B, S, 4], compute y[b,t,c] = sum_{k=0..3} w[b,t,k] * x[b,t-3+k,c] (zero-padded left).",
        """
import torch
import torch.nn.functional as F

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4, 1024, 2048), device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn((4, 1024, 4), device=device, dtype=torch.bfloat16, generator=g) * 0.25
    return (x, w)

def reference_fn(x, w):
    xp = F.pad(x.float(), (0, 0, 3, 0))
    wf = w.float()
    out = (
        wf[..., 0:1] * xp[:, 0:-3, :]
        + wf[..., 1:2] * xp[:, 1:-2, :]
        + wf[..., 2:3] * xp[:, 2:-1, :]
        + wf[..., 3:4] * xp[:, 3:, :]
    )
    return out.to(x.dtype)
""",
    ),
    _p(
        "attn_07_packed_causal_conv",
        "attention_gating",
        "triton",
        "Packed-Document Causal Short Conv1D (K=4)",
        "Causal depthwise conv1d over [B, S, C] with document IDs doc_ids [B, S] so taps never cross document boundaries.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4, 1024, 1536), device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn((1536, 4), device=device, dtype=torch.bfloat16, generator=g) * 0.25
    doc_ids = torch.arange(1024, device=device).div(128, rounding_mode="floor").unsqueeze(0).expand(4, -1).contiguous()
    return (x, w, doc_ids)

def reference_fn(x, w, doc_ids):
    B, S, C = x.shape
    xf = x.float()
    wf = w.float()
    out = torch.zeros_like(xf)
    for k in range(4):
        shift = 3 - k
        if shift == 0:
            out = out + xf * wf[:, k]
        else:
            same = (doc_ids[:, shift:] == doc_ids[:, :-shift]).unsqueeze(-1)
            out[:, shift:, :] = out[:, shift:, :] + torch.where(same, xf[:, :-shift, :] * wf[:, k], 0.0)
    return out.to(x.dtype)
""",
    ),
    _p(
        "attn_08_message_gate_mix",
        "attention_gating",
        "cuda",
        "Fused Message Gate Mix (Loop Residual)",
        "Compute sigmoid(g) * msg + (1 - sigmoid(g)) * h in fp32 and cast to bf16.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    h = torch.randn((4096, 2304), device=device, dtype=torch.bfloat16, generator=g)
    msg = torch.randn((4096, 2304), device=device, dtype=torch.bfloat16, generator=g)
    gate = torch.randn((4096, 2304), device=device, dtype=torch.bfloat16, generator=g)
    return (h, msg, gate)

def reference_fn(h, msg, gate):
    s = torch.sigmoid(gate.float())
    return (s * msg.float() + (1.0 - s) * h.float()).to(h.dtype)
""",
    ),
    _p(
        "attn_09_alibi_causal_softmax",
        "attention_gating",
        "cuda",
        "Fused ALiBi Positional Bias + Causal Softmax",
        "Add ALiBi slopes[h] * (j - i) to scores [B, H, S, S], apply causal mask, and compute softmax.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    scores = torch.randn((4, 16, 512, 512), device=device, dtype=torch.bfloat16, generator=g)
    slopes = torch.linspace(0.01, 0.5, 16, device=device, dtype=torch.float32)
    return (scores, slopes)

def reference_fn(scores, slopes):
    S = scores.shape[-1]
    idx = torch.arange(S, device=scores.device, dtype=torch.float32)
    dist = idx[None, :] - idx[:, None]
    bias = slopes.view(1, -1, 1, 1) * dist.view(1, 1, S, S)
    s = scores.float() + bias
    mask = torch.triu(torch.ones((S, S), device=scores.device, dtype=torch.bool), diagonal=1)
    s = s.masked_fill(mask, float("-inf"))
    return torch.softmax(s, dim=-1).to(scores.dtype)
""",
    ),
    _p(
        "attn_10_online_logsumexp_scale",
        "attention_gating",
        "cuda",
        "Fused Temperature-Scaled LogSumExp",
        "Compute temperature-scaled logsumexp over last dim of [N, V] with temperature=0.7 in fp32.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((2048, 8192), device=device, dtype=torch.bfloat16, generator=g)
    return (x,)

def reference_fn(x):
    return torch.logsumexp(x.float() / 0.7, dim=-1)
""",
    ),
    # -------------------------------------------------------------------------
    # Category 3: MoE, Routing & Linear Epilogues (10)
    # -------------------------------------------------------------------------
    _p(
        "moe_01_topk_router_softmax",
        "moe_epilogues",
        "triton",
        "Fused MoE Softmax + Top-8 Selection & Renorm",
        "Given router logits [N, 128], compute softmax, select top-8 experts per token, renormalize their weights to sum to 1.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((8192, 128), device=device, dtype=torch.bfloat16, generator=g)
    return (logits,)

def reference_fn(logits):
    probs = torch.softmax(logits.float(), dim=-1)
    vals, idx = torch.topk(probs, k=8, dim=-1)
    vals = vals / (vals.sum(dim=-1, keepdim=True) + 1e-8)
    return vals.to(torch.float32), idx.to(torch.int64)
""",
    ),
    _p(
        "moe_02_token_gather",
        "moe_epilogues",
        "triton",
        "MoE Permuted Token Gather",
        "Gather rows from hidden [N, H] using permuted token indices perm [N*K] where token_id = perm // K.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4096, 2304), device=device, dtype=torch.bfloat16, generator=g)
    perm = torch.randperm(4096 * 8, device=device, generator=g)
    return (x, perm)

def reference_fn(x, perm):
    tok_idx = perm // 8
    return x.index_select(0, tok_idx)
""",
    ),
    _p(
        "moe_03_weighted_combine",
        "moe_epilogues",
        "triton",
        "Fused MoE FP32-Accumulated Weighted Combine",
        "Given expert outputs y [N*K, H], inverse permutation inv_perm [N, K], and weights w [N, K], compute sum_k w[n,k] * y[inv_perm[n,k]] in fp32 -> bf16.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    N, K, H = 2048, 8, 2304
    y = torch.randn((N * K, H), device=device, dtype=torch.bfloat16, generator=g)
    inv_perm = torch.randperm(N * K, device=device, generator=g).view(N, K)
    w = torch.softmax(torch.randn((N, K), device=device, dtype=torch.float32, generator=g), dim=-1)
    return (y, inv_perm, w)

def reference_fn(y, inv_perm, w):
    N, K = inv_perm.shape
    gathered = y[inv_perm.reshape(-1)].view(N, K, -1).float()
    out = (gathered * w.unsqueeze(-1)).sum(dim=1)
    return out.to(y.dtype)
""",
    ),
    _p(
        "moe_04_block_attn_residual",
        "moe_epilogues",
        "triton",
        "Fused Block Attention Residual (K=8 Blocks)",
        "Given stacked blocks V [K, N, D] and query q [D], compute softmax_k(RMSNorm(V[k]) . q) weighted sum over k.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    V = torch.randn((8, 2048, 2304), device=device, dtype=torch.bfloat16, generator=g)
    q = torch.randn((2304,), device=device, dtype=torch.float32, generator=g)
    return (V, q)

def reference_fn(V, q):
    Vf = V.float()
    Vn = Vf * torch.rsqrt(Vf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    logits = torch.einsum("knd,d->kn", Vn, q)
    w = torch.softmax(logits, dim=0)
    out = (Vf * w.unsqueeze(-1)).sum(dim=0)
    return out.to(V.dtype)
""",
    ),
    _p(
        "moe_05_multi_query_msg_residual",
        "moe_epilogues",
        "triton",
        "Fused Multi-Query Message Attention Residual (M=4)",
        "Given blocks V [6, N, D] and queries Q [4, D], compute M=4 attention-weighted block mixtures in a single pass over V.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    V = torch.randn((6, 2048, 1536), device=device, dtype=torch.bfloat16, generator=g)
    Q = torch.randn((4, 1536), device=device, dtype=torch.float32, generator=g)
    return (V, Q)

def reference_fn(V, Q):
    Vf = V.float()
    Vn = Vf * torch.rsqrt(Vf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    logits = torch.einsum("knd,md->mkn", Vn, Q)
    w = torch.softmax(logits, dim=1)
    out = torch.einsum("mkn,knd->nmd", w, Vf)
    return out.to(V.dtype)
""",
    ),
    _p(
        "moe_06_bias_gelu_residual",
        "moe_epilogues",
        "cuda",
        "Fused Bias + GELU + Residual Epilogue",
        "Compute residual + gelu(x + bias, tanh) in fp32 and cast to bf16.",
        """
import torch
import torch.nn.functional as F

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g)
    bias = torch.randn((3072,), device=device, dtype=torch.bfloat16, generator=g)
    res = torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g)
    return (x, bias, res)

def reference_fn(x, bias, res):
    return (res.float() + F.gelu(x.float() + bias.float(), approximate="tanh")).to(x.dtype)
""",
    ),
    _p(
        "moe_07_lora_scaled_add",
        "moe_epilogues",
        "cuda",
        "Fused LoRA Scaled Add + Bias",
        "Compute base_out + scale * lora_out + bias with scale=2.0 in a single elementwise kernel.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    base_out = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g)
    lora_out = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g)
    bias = torch.randn((4096,), device=device, dtype=torch.bfloat16, generator=g)
    return (base_out, lora_out, bias)

def reference_fn(base_out, lora_out, bias):
    return (base_out.float() + 2.0 * lora_out.float() + bias.float()).to(base_out.dtype)
""",
    ),
    _p(
        "moe_08_sigmoid_topk_router",
        "moe_epilogues",
        "triton",
        "DeepSeek-Style Sigmoid + Bias Top-8 Router",
        "Compute s=sigmoid(logits), select top-8 using (s + bias), gather un-biased s values, and normalize by their sum.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((8192, 128), device=device, dtype=torch.bfloat16, generator=g)
    bias = torch.randn((128,), device=device, dtype=torch.float32, generator=g) * 0.1
    return (logits, bias)

def reference_fn(logits, bias):
    s = torch.sigmoid(logits.float())
    _, idx = torch.topk(s + bias.unsqueeze(0), k=8, dim=-1)
    vals = torch.gather(s, -1, idx)
    vals = vals / (vals.sum(dim=-1, keepdim=True) + 1e-8)
    return vals.to(torch.float32), idx.to(torch.int64)
""",
    ),
    _p(
        "moe_09_rmsnorm_cast_residual",
        "moe_epilogues",
        "cuda",
        "Fused Pre-Norm + Residual Branch Output",
        "Return both fp32 residual x_fp32 + y_bf16 and its bf16 RMSNorm with weight w.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4096, 2304), device=device, dtype=torch.float32, generator=g)
    y = torch.randn((4096, 2304), device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn((2304,), device=device, dtype=torch.bfloat16, generator=g)
    return (x, y, w)

def reference_fn(x, y, w):
    h = x + y.float()
    rstd = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return (h * rstd * w.float()).to(torch.bfloat16), h
""",
    ),
    _p(
        "moe_10_expert_load_balance_aux",
        "moe_epilogues",
        "cuda",
        "Fused MoE Auxiliary Load-Balancing Loss",
        "Given router probs [N, E] and top-1 chosen expert ids [N], compute E * sum_e (f_e * P_e) scalar load-balance loss.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    probs = torch.softmax(torch.randn((8192, 128), device=device, dtype=torch.float32, generator=g), dim=-1)
    top1 = probs.argmax(dim=-1)
    return (probs, top1)

def reference_fn(probs, top1):
    N, E = probs.shape
    f = torch.bincount(top1, minlength=E).float() / float(N)
    P = probs.mean(dim=0)
    return (E * (f * P).sum()).to(torch.float32)
""",
    ),
    # -------------------------------------------------------------------------
    # Category 4: Quantization, Compression & Bitwise Ops (10)
    # -------------------------------------------------------------------------
    _p(
        "quant_01_per_row_int8_quant",
        "quantization",
        "triton",
        "Per-Row Symmetric INT8 Quantization",
        "Quantize x [N, D] bf16 to int8 per row: scale = amax / 127.0 (clamped >=1e-8), q = round(x / scale).clamp(-127, 127).",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g)
    return (x,)

def reference_fn(x):
    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0).to(torch.int8)
    return q, scale.squeeze(-1)
""",
        rtol=1e-2,
        atol=1.0,  # rounding boundary ties on int8 can differ by 1 ULP
    ),
    _p(
        "quant_02_per_row_int8_dequant",
        "quantization",
        "cuda",
        "Per-Row INT8 Dequantize + Bias + SiLU",
        "Dequantize q [N, D] int8 with scale [N], add bias [D], and apply SiLU -> bf16.",
        """
import torch
import torch.nn.functional as F

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randint(-127, 128, (4096, 4096), device=device, dtype=torch.int8, generator=g)
    scale = torch.rand((4096,), device=device, dtype=torch.float32, generator=g) * 0.05 + 1e-3
    bias = torch.randn((4096,), device=device, dtype=torch.bfloat16, generator=g) * 0.2
    return (q, scale, bias)

def reference_fn(q, scale, bias):
    y = q.float() * scale.unsqueeze(-1) + bias.float()
    return F.silu(y).to(torch.bfloat16)
""",
    ),
    _p(
        "quant_03_group128_int8_quant",
        "quantization",
        "triton",
        "Group-128 Symmetric INT8 Quantization",
        "Quantize [N, D] (D % 128 == 0) in groups of 128 along D into int8 + fp32 scales [N, D//128].",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g)
    return (x,)

def reference_fn(x):
    N, D = x.shape
    xg = x.float().view(N, D // 128, 128)
    scale = (xg.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(xg / scale), -127.0, 127.0).to(torch.int8).view(N, D)
    return q, scale.squeeze(-1)
""",
        rtol=1e-2,
        atol=1.0,
    ),
    _p(
        "quant_04_group128_dequant",
        "quantization",
        "cuda",
        "Group-128 INT8 Dequantization to BF16",
        "Dequantize q [N, D] int8 with group-128 scales [N, D//128] directly to bf16.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randint(-127, 128, (4096, 4096), device=device, dtype=torch.int8, generator=g)
    scale = torch.rand((4096, 32), device=device, dtype=torch.float32, generator=g) * 0.05 + 1e-3
    return (q, scale)

def reference_fn(q, scale):
    N, D = q.shape
    out = q.float().view(N, D // 128, 128) * scale.unsqueeze(-1)
    return out.view(N, D).to(torch.bfloat16)
""",
    ),
    _p(
        "quant_05_per_row_fp8_quant",
        "quantization",
        "triton",
        "Per-Row FP8 E4M3 Quantization",
        "Quantize rows [N, D] bf16 to float8_e4m3fn with scale = clamp(amax / 448.0, min=1e-12).",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g)
    return (x,)

def reference_fn(x):
    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
    codes = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return codes, scale
""",
        rtol=5e-2,
        atol=5e-2,
    ),
    _p(
        "quant_06_blockwise_fp8_quant",
        "quantization",
        "triton",
        "128x128 Blockwise FP8 E4M3 Quantization",
        "Quantize [M, N] bf16 to float8_e4m3fn with 128x128 block scales [M//128, N//128].",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((2048, 4096), device=device, dtype=torch.bfloat16, generator=g)
    return (x,)

def reference_fn(x):
    M, N = x.shape
    xb = x.float().view(M // 128, 128, N // 128, 128)
    scale = (xb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
    codes = (xb / scale[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(M, N)
    return codes, scale.to(torch.bfloat16)
""",
        rtol=5e-2,
        atol=5e-2,
    ),
    _p(
        "quant_07_int4_pack_unpack_dequant",
        "quantization",
        "cuda",
        "Packed UINT8 Dual-INT4 Dequantization",
        "Unpack low/high 4-bit unsigned nibbles from packed [M, N//2] uint8, subtract zero_point=8, multiply by group-64 scale -> bf16.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    packed = torch.randint(0, 256, (2048, 2048), device=device, dtype=torch.uint8, generator=g)
    scale = torch.rand((2048, 64), device=device, dtype=torch.float32, generator=g) * 0.1 + 1e-3
    return (packed, scale)

def reference_fn(packed, scale):
    M, half_N = packed.shape
    lo = (packed & 0x0F).to(torch.float32) - 8.0
    hi = ((packed >> 4) & 0x0F).to(torch.float32) - 8.0
    unpacked = torch.stack([lo, hi], dim=-1).view(M, half_N * 2)
    out = unpacked.view(M, -1, 64) * scale.unsqueeze(-1)
    return out.view(M, half_N * 2).to(torch.bfloat16)
""",
    ),
    _p(
        "quant_08_fp8_dequant_residual",
        "quantization",
        "cuda",
        "Per-Row FP8 Dequantize + Residual Add",
        "Dequantize fp8 codes [N, D] using row scales [N, 1] and add residual [N, D] bf16.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4096, 4096), device=device, dtype=torch.float32, generator=g)
    scale = (x.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
    codes = (x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    res = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g)
    return (codes, scale, res)

def reference_fn(codes, scale, res):
    return (codes.float() * scale + res.float()).to(torch.bfloat16)
""",
    ),
    _p(
        "quant_09_hadamard_sign_flip_quant",
        "quantization",
        "cuda",
        "Sign-Flip SmoothQuant Scale + INT8 Quant",
        "Multiply x [N, D] by channel smooth_scale [D], then per-row symmetric INT8 quantize.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g)
    smooth = torch.rand((2048,), device=device, dtype=torch.float32, generator=g) + 0.5
    return (x, smooth)

def reference_fn(x, smooth):
    xs = x.float() * smooth.unsqueeze(0)
    scale = (xs.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(xs / scale), -127.0, 127.0).to(torch.int8)
    return q, scale.squeeze(-1)
""",
        rtol=1e-2,
        atol=1.0,
    ),
    _p(
        "quant_10_nf4_lut_dequant",
        "quantization",
        "cuda",
        "4-Bit LUT (NF4-style) Dequantize",
        "Index 16-entry fp32 lookup table using low/high nibbles of packed uint8 [M, N//2] and multiply by row absmax scale [M, 1].",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    packed = torch.randint(0, 256, (2048, 2048), device=device, dtype=torch.uint8, generator=g)
    lut = torch.linspace(-1.0, 1.0, 16, device=device, dtype=torch.float32)
    scale = torch.rand((2048, 1), device=device, dtype=torch.float32, generator=g) * 0.5 + 0.05
    return (packed, lut, scale)

def reference_fn(packed, lut, scale):
    M, half_N = packed.shape
    lo = lut[(packed & 0x0F).long()]
    hi = lut[((packed >> 4) & 0x0F).long()]
    out = torch.stack([lo, hi], dim=-1).view(M, half_N * 2) * scale
    return out.to(torch.bfloat16)
""",
    ),
    # -------------------------------------------------------------------------
    # Category 5: Optimizers, Reductions & Losses (10)
    # -------------------------------------------------------------------------
    _p(
        "opt_01_adamw_step",
        "optim_losses",
        "triton",
        "Fused Decoupled AdamW Step",
        "Compute one decoupled AdamW step returning updated (p_new, m_new, v_new) with lr=1e-4, beta1=0.9, beta2=0.999, wd=0.01, eps=1e-8, step=10.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    N = 8 * 1024 * 1024
    p = torch.randn((N,), device=device, dtype=torch.float32, generator=g)
    grad = torch.randn((N,), device=device, dtype=torch.bfloat16, generator=g) * 0.1
    m = torch.randn((N,), device=device, dtype=torch.float32, generator=g) * 0.01
    v = torch.rand((N,), device=device, dtype=torch.float32, generator=g) * 0.01 + 1e-6
    return (p, grad, m, v)

def reference_fn(p, grad, m, v):
    lr, b1, b2, wd, eps, step = 1e-4, 0.9, 0.999, 0.01, 1e-8, 10
    gf = grad.float()
    m_new = b1 * m + (1.0 - b1) * gf
    v_new = b2 * v + (1.0 - b2) * gf * gf
    bc1 = 1.0 - b1 ** step
    bc2 = 1.0 - b2 ** step
    p_new = p * (1.0 - lr * wd) - lr * (m_new / bc1) / (torch.sqrt(v_new / bc2) + eps)
    return p_new, m_new, v_new
""",
        rtol=1e-4,
        atol=1e-5,
    ),
    _p(
        "opt_02_lion_step",
        "optim_losses",
        "cuda",
        "Fused Lion Optimizer Step",
        "Compute Lion update: u = sign(b1*m + (1-b1)*g), p_new = p*(1-lr*wd) - lr*u, m_new = b2*m + (1-b2)*g.",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    N = 8 * 1024 * 1024
    p = torch.randn((N,), device=device, dtype=torch.float32, generator=g)
    grad = torch.randn((N,), device=device, dtype=torch.bfloat16, generator=g)
    m = torch.randn((N,), device=device, dtype=torch.float32, generator=g)
    return (p, grad, m)

def reference_fn(p, grad, m):
    lr, b1, b2, wd = 1e-4, 0.9, 0.99, 0.01
    gf = grad.float()
    u = torch.sign(b1 * m + (1.0 - b1) * gf)
    p_new = p * (1.0 - lr * wd) - lr * u
    m_new = b2 * m + (1.0 - b2) * gf
    return p_new, m_new
""",
        rtol=1e-4,
        atol=1e-5,
    ),
    _p(
        "opt_03_cross_entropy_logits",
        "optim_losses",
        "triton",
        "Fused Cross-Entropy Loss From Logits",
        "Compute mean cross-entropy over logits [N, V] bf16 and targets [N] int64 with ignore_index=-100.",
        """
import torch
import torch.nn.functional as F

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((1024, 32768), device=device, dtype=torch.bfloat16, generator=g)
    targets = torch.randint(0, 32768, (1024,), device=device, dtype=torch.int64, generator=g)
    targets[::16] = -100
    return (logits, targets)

def reference_fn(logits, targets):
    return F.cross_entropy(logits.float(), targets, ignore_index=-100)
""",
    ),
    _p(
        "opt_04_softcap_cross_entropy",
        "optim_losses",
        "triton",
        "Fused Softcapped Cross-Entropy Loss (cap=30)",
        "Apply 30.0 * tanh(logits / 30.0) and compute mean cross-entropy loss with ignore_index=-100 in one pass.",
        """
import torch
import torch.nn.functional as F

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((1024, 32768), device=device, dtype=torch.bfloat16, generator=g) * 15.0
    targets = torch.randint(0, 32768, (1024,), device=device, dtype=torch.int64, generator=g)
    targets[::10] = -100
    return (logits, targets)

def reference_fn(logits, targets):
    capped = 30.0 * torch.tanh(logits.float() / 30.0)
    return F.cross_entropy(capped, targets, ignore_index=-100)
""",
    ),
    _p(
        "opt_05_grpo_kl_surrogate",
        "optim_losses",
        "triton",
        "Fused GRPO Clipped Surrogate + k3 KL Loss",
        "Compute masked mean GRPO loss: -min(r*A, clip(r,0.8,1.2)*A) + 0.04*(exp(ref-lp) - (ref-lp) - 1) where r=exp(lp-old_lp).",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    lp = -torch.rand((64, 2048), device=device, dtype=torch.float32, generator=g) * 4.0
    old_lp = lp + torch.randn((64, 2048), device=device, dtype=torch.float32, generator=g) * 0.1
    ref_lp = lp + torch.randn((64, 2048), device=device, dtype=torch.float32, generator=g) * 0.15
    adv = torch.randn((64, 1), device=device, dtype=torch.float32, generator=g)
    mask = (torch.rand((64, 2048), device=device, generator=g) > 0.2).to(torch.float32)
    return (lp, old_lp, ref_lp, adv, mask)

def reference_fn(lp, old_lp, ref_lp, adv, mask):
    ratio = torch.exp(lp - old_lp)
    s1 = ratio * adv
    s2 = torch.clamp(ratio, 0.8, 1.2) * adv
    pg = -torch.minimum(s1, s2)
    d = ref_lp - lp
    kl = torch.exp(d) - d - 1.0
    loss = (pg + 0.04 * kl) * mask
    return loss.sum() / mask.sum().clamp_min(1.0)
""",
        rtol=1e-4,
        atol=1e-4,
    ),
    _p(
        "opt_06_z_loss_ce",
        "optim_losses",
        "triton",
        "Fused Cross-Entropy + Router/LM Z-Loss",
        "Compute mean CE(logits, targets) + 1e-4 * mean(logsumexp(logits)^2) over valid tokens.",
        """
import torch
import torch.nn.functional as F

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((1024, 32768), device=device, dtype=torch.bfloat16, generator=g)
    targets = torch.randint(0, 32768, (1024,), device=device, dtype=torch.int64, generator=g)
    return (logits, targets)

def reference_fn(logits, targets):
    lf = logits.float()
    lse = torch.logsumexp(lf, dim=-1)
    ce = F.cross_entropy(lf, targets)
    return ce + 1e-4 * (lse * lse).mean()
""",
    ),
    _p(
        "opt_07_label_smooth_ce",
        "optim_losses",
        "triton",
        "Fused Label-Smoothing Cross-Entropy (eps=0.1)",
        "Compute label-smoothed cross-entropy (smoothing=0.1) on logits [1024, 32768] bf16 in one pass.",
        """
import torch
import torch.nn.functional as F

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((1024, 32768), device=device, dtype=torch.bfloat16, generator=g)
    targets = torch.randint(0, 32768, (1024,), device=device, dtype=torch.int64, generator=g)
    return (logits, targets)

def reference_fn(logits, targets):
    return F.cross_entropy(logits.float(), targets, label_smoothing=0.1)
""",
    ),
    _p(
        "opt_08_grad_clip_scale",
        "optim_losses",
        "cuda",
        "Fused Global L2 Grad-Norm Clipping",
        "Compute global L2 norm of g [16M] fp32 and scale g by min(1.0, 1.0 / (norm + 1e-6)).",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    grad = torch.randn((16 * 1024 * 1024,), device=device, dtype=torch.float32, generator=g) * 0.01
    return (grad,)

def reference_fn(grad):
    norm = torch.linalg.vector_norm(grad)
    scale = torch.clamp(1.0 / (norm + 1e-6), max=1.0)
    return grad * scale
""",
        rtol=1e-4,
        atol=1e-5,
    ),
    _p(
        "opt_09_ema_weight_update",
        "optim_losses",
        "cuda",
        "Fused Exponential Moving Average (EMA) + BF16 Copy",
        "Update shadow_fp32 = 0.999 * shadow_fp32 + 0.001 * param_bf16 and return (shadow_fp32, shadow_bf16).",
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    N = 16 * 1024 * 1024
    shadow = torch.randn((N,), device=device, dtype=torch.float32, generator=g)
    param = torch.randn((N,), device=device, dtype=torch.bfloat16, generator=g)
    return (shadow, param)

def reference_fn(shadow, param):
    new_s = 0.999 * shadow + 0.001 * param.float()
    return new_s, new_s.to(torch.bfloat16)
""",
        rtol=1e-4,
        atol=1e-5,
    ),
    _p(
        "opt_10_cosine_sim_matrix",
        "optim_losses",
        "cuda",
        "Row-wise Paired Cosine Similarity + Margin Loss",
        "Compute per-row cosine similarity between a [8192, 1024] and b [8192, 1024] and return relu(0.5 - cos_sim).mean().",
        """
import torch
import torch.nn.functional as F

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    a = torch.randn((8192, 1024), device=device, dtype=torch.bfloat16, generator=g)
    b = torch.randn((8192, 1024), device=device, dtype=torch.bfloat16, generator=g)
    return (a, b)

def reference_fn(a, b):
    cos = F.cosine_similarity(a.float(), b.float(), dim=-1, eps=1e-6)
    return torch.relu(0.5 - cos).mean()
""",
    ),
]


# =============================================================================
# 4 REAL FuSE SELF-IMPROVEMENT TARGETS (Gen 1 -> FuSE v1 -> Gen 2 RSI loop)
# Directly mirror hot paths in halo/trainers/fuse/optim/ & weights/fp8.py
# =============================================================================

FUSE_RSI_PROBLEMS: list[KernelProblem] = [
    _p(
        "fuse_rsi_01_adafactor_vr_vc_ema",
        "fuse_rsi",
        "triton",
        "FuSE Adafactor Single-Pass Row+Col Second-Moment EMA",
        (
            "In halo/trainers/fuse/optim/adafactor.py, updating vr (row mean of g^2) and vc (col mean of g^2) "
            "currently launches two separate PyTorch reductions over the 26.39B gradient tensor, materializing "
            "FP32 g^2 twice. Fuse both EMA updates into a single GPU pass over grad [E, R, C] bf16: "
            "vr_new = beta2 * vr + (1 - beta2) * (mean_c(g^2) + eps1), "
            "vc_new = beta2 * vc + (1 - beta2) * (mean_r(g^2) + eps1)."
        ),
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    # Realistic Inkling-2-Mini MoE expert stack slice [32, 1024, 2304] (~75M elems)
    grad = torch.randn((32, 1024, 2304), device=device, dtype=torch.bfloat16, generator=g) * 0.1
    vr = torch.rand((32, 1024), device=device, dtype=torch.float32, generator=g) * 0.01 + 1e-6
    vc = torch.rand((32, 2304), device=device, dtype=torch.float32, generator=g) * 0.01 + 1e-6
    return (grad, vr, vc)

def reference_fn(grad, vr, vc):
    beta2 = 0.8
    eps1 = 1e-30
    g2 = grad.float().pow(2)
    vr_new = beta2 * vr + (1.0 - beta2) * (g2.mean(dim=-1) + eps1)
    vc_new = beta2 * vc + (1.0 - beta2) * (g2.mean(dim=-2) + eps1)
    return vr_new, vc_new
""",
        rtol=1e-3,
        atol=1e-5,
        split="fuse_rsi",
    ),
    _p(
        "fuse_rsi_02_adafactor_norm_sq",
        "fuse_rsi",
        "triton",
        "FuSE Adafactor 2D-Tiled Normalized Square Sum",
        (
            "In halo/trainers/fuse/optim/triton_kernels.py, _sum_normalized_square_kernel uses 1D flat offsets "
            "with expensive int64 modulo/div per element and re-loads vr/vc per element. Compute scalar "
            "sum((grad / (sqrt((vr / (vr_mean + eps)) * vc) + eps))^2) over [E, R, C] bf16 using 2D tiling."
        ),
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    grad = torch.randn((32, 1024, 2304), device=device, dtype=torch.bfloat16, generator=g) * 0.1
    vr = torch.rand((32, 1024), device=device, dtype=torch.float32, generator=g) * 0.01 + 1e-4
    vc = torch.rand((32, 2304), device=device, dtype=torch.float32, generator=g) * 0.01 + 1e-4
    return (grad, vr, vc)

def reference_fn(grad, vr, vc):
    eps = 1e-8
    vr_mean = vr.mean(dim=-1, keepdim=True)
    denom = torch.sqrt((vr / (vr_mean + eps)).unsqueeze(-1) * vc.unsqueeze(-2)) + eps
    normed = grad.float() / denom
    return (normed * normed).sum()
""",
        rtol=1e-3,
        atol=1e-2,
        split="fuse_rsi",
    ),
    _p(
        "fuse_rsi_03_adafactor_apply_2d",
        "fuse_rsi",
        "triton",
        "FuSE Adafactor 2D-Tiled Decoupled Parameter Update",
        (
            "In halo/trainers/fuse/optim/triton_kernels.py, _apply_factored_update_kernel uses 1D int64 div/mod "
            "and re-reads vr/vc per element. Fuse the 2D-tiled factored Adafactor parameter update over "
            "param [E, R, C] bf16: denom = sqrt((vr/(vr_mean+eps))*vc)+eps, upd = (grad/denom)/scale, "
            "out = ((param * pre_factor - upd * lr) * post_factor).to(bf16)."
        ),
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    param = torch.randn((32, 1024, 2304), device=device, dtype=torch.bfloat16, generator=g)
    grad = torch.randn((32, 1024, 2304), device=device, dtype=torch.bfloat16, generator=g) * 0.1
    vr = torch.rand((32, 1024), device=device, dtype=torch.float32, generator=g) * 0.01 + 1e-4
    vc = torch.rand((32, 2304), device=device, dtype=torch.float32, generator=g) * 0.01 + 1e-4
    scale = torch.tensor(1.25, device=device, dtype=torch.float32)
    return (param, grad, vr, vc, scale)

def reference_fn(param, grad, vr, vc, scale):
    eps, lr, pre_factor, post_factor = 1e-8, 1e-4, 0.9999, 1.0
    vr_mean = vr.mean(dim=-1, keepdim=True)
    denom = torch.sqrt((vr / (vr_mean + eps)).unsqueeze(-1) * vc.unsqueeze(-2)) + eps
    upd = (grad.float() / denom) / scale
    out = (param.float() * pre_factor - upd * lr) * post_factor
    return out.to(torch.bfloat16)
""",
        rtol=1e-2,
        atol=1e-2,
        split="fuse_rsi",
    ),
    _p(
        "fuse_rsi_04_fp8_blockwise_dequant",
        "fuse_rsi",
        "triton",
        "FuSE Blockwise 128x128 FP8 E4M3 -> BF16 Dequantize",
        (
            "In halo/trainers/fuse/weights/fp8.py, dequantize_blockwise allocates a 4x larger FP32 tensor "
            "(codes.float().reshape(...) * scale). Write a single-pass fused Triton kernel that dequantizes "
            "codes [E, M, N] float8_e4m3fn with blockwise scales [E, M//128, N//128] bf16 directly to [E, M, N] bf16."
        ),
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    E, M, N = 16, 1024, 2048
    x = torch.randn((E, M, N), device=device, dtype=torch.float32, generator=g)
    xb = x.view(E, M // 128, 128, N // 128, 128)
    scale = (xb.abs().amax(dim=(2, 4)) / 448.0).clamp_min(1e-12).to(torch.bfloat16)
    codes = (xb / scale.float()[:, :, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(E, M, N)
    return (codes, scale)

def reference_fn(codes, scale):
    E, M, N = codes.shape
    blocked = codes.float().view(E, M // 128, 128, N // 128, 128)
    s = scale.float().view(E, M // 128, 1, N // 128, 1)
    return (blocked * s).to(torch.bfloat16).view(E, M, N)
""",
        rtol=2e-2,
        atol=2e-2,
        split="fuse_rsi",
    ),
    _p(
        "inkling_rsi_05_rmsnorm_residual",
        "fuse_rsi",
        "triton",
        "Inkling-2-Mini Rollout Fused Residual Add + RMSNorm",
        (
            "In Inkling-2-Mini's 24-layer decode/rollout loop, residual addition and RMSNorm run as "
            "separate BF16 memory passes on hidden state [B, H=2048]. Write a single-pass fused Triton "
            "kernel returning (normed, updated_residual) where updated_residual = x + residual and "
            "normed = rms_norm(updated_residual, weight, eps=1e-6) in BF16."
        ),
        """
import torch

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    B, H = 4096, 2048
    x = torch.randn((B, H), device=device, dtype=torch.bfloat16, generator=g)
    residual = torch.randn((B, H), device=device, dtype=torch.bfloat16, generator=g)
    weight = torch.randn((H,), device=device, dtype=torch.bfloat16, generator=g) * 0.2 + 1.0
    return (x, residual, weight)

def reference_fn(x, residual, weight):
    h = x.float() + residual.float()
    rstd = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    out = (h * rstd) * weight.float()
    return (out.to(torch.bfloat16), h.to(torch.bfloat16))
""",
        rtol=2e-2,
        atol=2e-2,
        split="fuse_rsi",
    ),
    _p(
        "inkling_rsi_06_moe_swiglu_act",
        "fuse_rsi",
        "triton",
        "Inkling-2-Mini MoE Fused Gate+Up Split SwiGLU Activation",
        (
            "In Inkling-2-Mini's 128-expert MoE blocks (both forward/backward training and decode rollouts), "
            "the fused gate_up projection outputs [M, 2*D] BF16, followed by chunk(2), SiLU(gate), and "
            "elementwise multiply with up. Write a single-pass fused Triton kernel computing "
            "silu(x[:, :D]) * x[:, D:] directly from [M, 2*D] BF16 -> [M, D] BF16."
        ),
        """
import torch
import torch.nn.functional as F

def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    M, D = 8192, 1408
    gate_up = torch.randn((M, 2 * D), device=device, dtype=torch.bfloat16, generator=g)
    return (gate_up,)

def reference_fn(gate_up):
    gate, up = gate_up.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
""",
        rtol=2e-2,
        atol=2e-2,
        split="fuse_rsi",
    ),
]


def get_problems(split: str = "eval") -> list[KernelProblem]:
    if split == "eval":
        return list(EVAL_PROBLEMS)
    if split == "fuse_rsi":
        return list(FUSE_RSI_PROBLEMS)
    if split == "all":
        return list(EVAL_PROBLEMS) + list(FUSE_RSI_PROBLEMS)
    if split == "kb_eval":
        from scripts.ft_inkling.kernelbench_loader import get_kernelbench_problems

        return get_kernelbench_problems("eval")
    if split == "full":
        from scripts.ft_inkling.kernelbench_loader import get_kernelbench_problems

        return list(EVAL_PROBLEMS) + get_kernelbench_problems("eval") + list(FUSE_RSI_PROBLEMS)
    raise ValueError(
        f"Unknown split {split!r}; expected 'eval', 'fuse_rsi', 'all', 'kb_eval', or 'full'"
    )
