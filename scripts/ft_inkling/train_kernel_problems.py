"""60 disjoint stateless GPU kernel training problems for Online GPU-Verified GRPO (RLVR).

Strictly disjoint from all 50 held-out problems in ``kernel_problems.py::EVAL_PROBLEMS``
and all 4 targets in ``FUSE_RSI_PROBLEMS`` (distinct operators, activation families,
quantization schemes, optimizer rules, and loss formulas), while sharing the exact
``def kernel_fn(...)`` contract so on-policy RLVR transfers cleanly to held-out ops.
"""

from __future__ import annotations

from scripts.ft_inkling.verifier import KernelProblem


def _tp(
    pid: str,
    cat: str,
    title: str,
    desc: str,
    ref: str,
    *,
    rtol: float = 1e-2,
    atol: float = 1e-2,
) -> KernelProblem:
    return KernelProblem(
        problem_id=pid,
        category=cat,
        target_lang="triton",
        title=title,
        description=desc,
        reference_code=ref.strip(),
        rtol=rtol,
        atol=atol,
        split="train",
    )


TRAIN_KERNEL_PROBLEMS: list[KernelProblem] = [
    # --- Norms & Activations (12 disjoint ops) ---
    _tp(
        "tr_norm_01_rmsnorm_plain",
        "norms_activations",
        "Unweighted RMSNorm",
        "Apply unweighted RMSNorm (eps=1e-6) along last dim of x [4096, 2048] bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(x):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)
""",
    ),
    _tp(
        "tr_norm_02_mish_bias",
        "norms_activations",
        "Fused Bias + Mish Activation",
        "Compute mish(x + bias) where mish(z) = z * tanh(softplus(z)) in fp32 -> bf16.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((3072,), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(x, bias):
    return F.mish(x.float() + bias.float()).to(x.dtype)
""",
    ),
    _tp(
        "tr_norm_03_hardswish_residual",
        "norms_activations",
        "Fused HardSwish + Residual",
        "Compute res + hardswish(x) in fp32 -> bf16.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(x, res):
    return (res.float() + F.hardswish(x.float())).to(x.dtype)
""",
    ),
    _tp(
        "tr_norm_04_swiglu_plain",
        "norms_activations",
        "Standard SwiGLU (silu(gate) * up)",
        "Compute silu(gate) * up in fp32 -> bf16.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(gate, up):
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)
""",
    ),
    _tp(
        "tr_norm_05_layernorm_residual",
        "norms_activations",
        "Fused Residual + Affine LayerNorm",
        "Add residual + x, apply affine LayerNorm (w, b, eps=1e-5), return (normed, sum).",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(x, res, w, b):
    h = x.float() + res.float()
    m = h.mean(dim=-1, keepdim=True)
    v = (h - m).pow(2).mean(dim=-1, keepdim=True)
    y = (h - m) * torch.rsqrt(v + 1e-5) * w.float() + b.float()
    return y.to(x.dtype), h.to(x.dtype)
""",
    ),
    _tp(
        "tr_norm_06_leaky_relu_mul",
        "norms_activations",
        "Fused LeakyReLU(0.01) Gated Multiply",
        "Compute leaky_relu(a, 0.01) * b + c in fp32 -> bf16.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(a, b, c):
    return (F.leaky_relu(a.float(), 0.01) * b.float() + c.float()).to(a.dtype)
""",
    ),
    _tp(
        "tr_norm_07_softplus_scale",
        "norms_activations",
        "Fused Scaled Softplus + Residual",
        "Compute res + scale * softplus(x) with beta=1.0.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(x, res, scale):
    return (res.float() + scale.float() * F.softplus(x.float())).to(x.dtype)
""",
    ),
    _tp(
        "tr_norm_08_l2_normalize",
        "norms_activations",
        "Row-wise Unit L2 Normalization + Temperature",
        "Normalize each row of x [4096, 2048] to unit L2 norm (eps=1e-6) and scale by 2.5.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(x):
    xf = x.float()
    return (2.5 * xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)
""",
    ),
    _tp(
        "tr_norm_09_elu_bias_residual",
        "norms_activations",
        "Fused ELU + Bias + Residual",
        "Compute res + elu(x + bias, alpha=1.0) in fp32 -> bf16.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(x, bias, res):
    return (res.float() + F.elu(x.float() + bias.float())).to(x.dtype)
""",
    ),
    _tp(
        "tr_norm_10_rmsnorm_silu_mul",
        "norms_activations",
        "Fused RMSNorm + SiLU-Gated Multiply",
        "Compute silu(RMSNorm(x, w)) * y in fp32 -> bf16.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(x, y, w):
    xf = x.float()
    n = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()
    return (F.silu(n) * y.float()).to(x.dtype)
""",
    ),
    _tp(
        "tr_norm_11_quick_gelu_split",
        "norms_activations",
        "Split QuickGELU Gated MLP",
        "Split x [4096, 4096] into (a, b) and return (a * sigmoid(1.702 * a)) * b.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(x):
    a, b = x.float().chunk(2, dim=-1)
    return (a * torch.sigmoid(1.702 * a) * b).to(x.dtype)
""",
    ),
    _tp(
        "tr_norm_12_instancenorm_1d",
        "norms_activations",
        "InstanceNorm1D + ReLU",
        "Normalize [32, 256, 512] across last dim (L=512) with eps=1e-5, affine (w, b), and ReLU.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((32, 256, 512), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((256,), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((256,), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(x, w, b):
    xf = x.float()
    m = xf.mean(dim=-1, keepdim=True)
    v = (xf - m).pow(2).mean(dim=-1, keepdim=True)
    y = (xf - m) * torch.rsqrt(v + 1e-5) * w.float().view(1, -1, 1) + b.float().view(1, -1, 1)
    return torch.relu(y).to(x.dtype)
""",
    ),
    # --- Attention, Convs & Gating (12 disjoint ops) ---
    _tp(
        "tr_attn_01_row_softmax",
        "attention_gating",
        "Scaled Row Softmax (temp=0.5)",
        "Compute softmax(x / 0.5, dim=-1) on [4096, 2048] bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(x):
    return torch.softmax(x.float() / 0.5, dim=-1).to(x.dtype)
""",
    ),
    _tp(
        "tr_attn_02_row_log_softmax",
        "attention_gating",
        "Row Log-Softmax",
        "Compute log_softmax(x, dim=-1) on [4096, 2048] bf16 -> fp32.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(x):
    return torch.log_softmax(x.float(), dim=-1)
""",
    ),
    _tp(
        "tr_attn_03_masked_softmax",
        "attention_gating",
        "Boolean-Masked Row Softmax",
        "Apply boolean mask [4096, 1024] (False -> -inf) and compute row softmax.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4096, 1024), device=device, dtype=torch.bfloat16, generator=g)
    m = torch.rand((4096, 1024), device=device, generator=g) > 0.3
    m[:, 0] = True
    return (x, m)
def reference_fn(x, m):
    return torch.softmax(x.float().masked_fill(~m, float('-inf')), dim=-1).to(x.dtype)
""",
    ),
    _tp(
        "tr_attn_04_interleaved_rope",
        "attention_gating",
        "Interleaved-Pair RoPE (even/odd pairs)",
        "Apply interleaved (2i, 2i+1) rotary embedding to q [4, 512, 16, 128] using cos/sin [512, 64].",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((4, 512, 16, 128), device=device, dtype=torch.bfloat16, generator=g)
    ang = torch.randn((512, 64), device=device, dtype=torch.float32, generator=g)
    return (q, torch.cos(ang), torch.sin(ang))
def reference_fn(q, cos, sin):
    qf = q.float()
    q_even, q_odd = qf[..., 0::2], qf[..., 1::2]
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    out = torch.stack([q_even * c - q_odd * s, q_even * s + q_odd * c], dim=-1).flatten(-2)
    return out.to(q.dtype)
""",
    ),
    _tp(
        "tr_attn_05_causal_conv1d_k3",
        "attention_gating",
        "Causal Depthwise Conv1D (K=3)",
        "Causal depthwise conv1d (K=3) over x [4, 1024, 1536] with weight [1536, 3].",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4, 1024, 1536), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((1536, 3), device=device, dtype=torch.bfloat16, generator=g) * 0.3,
    )
def reference_fn(x, w):
    xt = F.pad(x.transpose(1, 2).float(), (2, 0))
    y = F.conv1d(xt, w.float().unsqueeze(1), groups=x.shape[-1])
    return y.transpose(1, 2).contiguous().to(x.dtype)
""",
    ),
    _tp(
        "tr_attn_06_tanh_gate_blend",
        "attention_gating",
        "Tanh-Gated Feature Blend",
        "Compute a + tanh(g) * (b - a) in fp32 -> bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(a, b, g):
    return (a.float() + torch.tanh(g.float()) * (b.float() - a.float())).to(a.dtype)
""",
    ),
    _tp(
        "tr_attn_07_masked_mean_pool",
        "attention_gating",
        "Masked Sequence Mean Pooling",
        "Mean-pool x [64, 512, 1024] over dim=1 weighted by binary mask [64, 512].",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((64, 512, 1024), device=device, dtype=torch.bfloat16, generator=g)
    m = (torch.rand((64, 512), device=device, generator=g) > 0.25).to(torch.float32)
    m[:, 0] = 1.0
    return (x, m)
def reference_fn(x, m):
    num = (x.float() * m.unsqueeze(-1)).sum(dim=1)
    den = m.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (num / den).to(x.dtype)
""",
    ),
    _tp(
        "tr_attn_08_glu_sigmoid",
        "attention_gating",
        "Fused Sigmoid GLU + Bias",
        "Split x [4096, 4096] into (a, b), add bias [2048] to a, return a * sigmoid(b).",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(x, bias):
    a, b = x.float().chunk(2, dim=-1)
    return ((a + bias.float()) * torch.sigmoid(b)).to(x.dtype)
""",
    ),
    _tp(
        "tr_attn_09_causal_softcap_only",
        "attention_gating",
        "Scaled Attention Logit Softcap (cap=30)",
        "Apply 30.0 * tanh((scores * 0.125) / 30.0) to [8, 16, 256, 256] bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((8, 16, 256, 256), device=device, dtype=torch.bfloat16, generator=g) * 5.0,)
def reference_fn(scores):
    return (30.0 * torch.tanh((scores.float() * 0.125) / 30.0)).to(scores.dtype)
""",
    ),
    _tp(
        "tr_attn_10_qkv_scale_bias",
        "attention_gating",
        "Fused QKV Bias + Per-Head Scale",
        "Add bias [24, 128] and multiply by per-head scale [24, 1] on q [4096, 24, 128].",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 24, 128), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((24, 128), device=device, dtype=torch.bfloat16, generator=g),
        torch.rand((24, 1), device=device, dtype=torch.float32, generator=g) + 0.5,
    )
def reference_fn(q, bias, scale):
    return ((q.float() + bias.float()) * scale).to(q.dtype)
""",
    ),
    _tp(
        "tr_attn_11_window_max_pool1d",
        "attention_gating",
        "Causal Window-4 Max Pool 1D",
        "Compute causal running max over window of 4 along seq dim of [8, 1024, 512] bf16.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((8, 1024, 512), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(x):
    xt = F.pad(x.transpose(1, 2).float(), (3, 0), value=-1e9)
    return F.max_pool1d(xt, kernel_size=4, stride=1).transpose(1, 2).contiguous().to(x.dtype)
""",
    ),
    _tp(
        "tr_attn_12_bilinear_gate",
        "attention_gating",
        "Bilinear Residual Gate (x * y + z)",
        "Compute silu(x) * y + z * w_scale in fp32 -> bf16.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(x, y, z, w):
    return (F.silu(x.float()) * y.float() + z.float() * w.float()).to(x.dtype)
""",
    ),
    # --- MoE, Routing & Epilogues (12 disjoint ops) ---
    _tp(
        "tr_moe_01_top2_router",
        "moe_epilogues",
        "Top-2 Softmax Router + Renorm (64 Experts)",
        "Softmax over [8192, 64], pick top-2 values & indices, renormalize top-2 weights.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((8192, 64), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(logits):
    p = torch.softmax(logits.float(), dim=-1)
    v, i = torch.topk(p, k=2, dim=-1)
    v = v / (v.sum(dim=-1, keepdim=True) + 1e-8)
    return v.to(torch.float32), i.to(torch.int64)
""",
    ),
    _tp(
        "tr_moe_02_top4_router",
        "moe_epilogues",
        "Top-4 Softmax Router + Renorm (32 Experts)",
        "Softmax over [8192, 32], pick top-4 values & indices, renormalize top-4 weights.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((8192, 32), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(logits):
    p = torch.softmax(logits.float(), dim=-1)
    v, i = torch.topk(p, k=4, dim=-1)
    v = v / (v.sum(dim=-1, keepdim=True) + 1e-8)
    return v.to(torch.float32), i.to(torch.int64)
""",
    ),
    _tp(
        "tr_moe_03_weighted_sum_4",
        "moe_epilogues",
        "Weighted 4-Expert Output Combine",
        "Combine expert outputs y [4096, 4, 2048] bf16 with weights w [4096, 4] fp32 -> [4096, 2048] bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 4, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.softmax(torch.randn((4096, 4), device=device, dtype=torch.float32, generator=g), dim=-1),
    )
def reference_fn(y, w):
    return (y.float() * w.unsqueeze(-1)).sum(dim=1).to(y.dtype)
""",
    ),
    _tp(
        "tr_moe_04_row_gather",
        "moe_epilogues",
        "Indexed Embedding / Row Gather + Scale",
        "Gather rows from table [8192, 2048] bf16 by idx [4096] and scale by sqrt(2048).",
        """
import torch, math
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((8192, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randint(0, 8192, (4096,), device=device, dtype=torch.int64, generator=g),
    )
def reference_fn(table, idx):
    return (table[idx].float() * math.sqrt(2048.0)).to(table.dtype)
""",
    ),
    _tp(
        "tr_moe_05_bias_silu_residual",
        "moe_epilogues",
        "Fused Bias + SiLU + Residual",
        "Compute res + silu(x + bias) in fp32 -> bf16.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((3072,), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(x, bias, res):
    return (res.float() + F.silu(x.float() + bias.float())).to(x.dtype)
""",
    ),
    _tp(
        "tr_moe_06_router_entropy",
        "moe_epilogues",
        "Router Probability Entropy Loss",
        "Given router logits [8192, 128] bf16, compute mean Shannon entropy -sum(p * log(p)) scalar.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((8192, 128), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(logits):
    lp = torch.log_softmax(logits.float(), dim=-1)
    p = torch.exp(lp)
    return (-(p * lp).sum(dim=-1)).mean()
""",
    ),
    _tp(
        "tr_moe_07_shared_routed_add",
        "moe_epilogues",
        "Fused Shared + Routed MoE Residual Add",
        "Compute x + shared_out + routed_scale * routed_out in fp32 -> bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.rand((4096, 1), device=device, dtype=torch.float32, generator=g),
    )
def reference_fn(x, shared_out, routed_out, routed_scale):
    return (x.float() + shared_out.float() + routed_scale * routed_out.float()).to(x.dtype)
""",
    ),
    _tp(
        "tr_moe_08_channel_affine_relu",
        "moe_epilogues",
        "Fused Channel Scale + Bias + ReLU6",
        "Compute relu6(x * scale + bias) on [4096, 3072] bf16.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g) * 3.0,
        torch.randn((3072,), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((3072,), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(x, scale, bias):
    return F.relu6(x.float() * scale.float() + bias.float()).to(x.dtype)
""",
    ),
    _tp(
        "tr_moe_09_expert_capacity_mask",
        "moe_epilogues",
        "Router Sigmoid + Threshold Masking",
        "Apply sigmoid(logits), zero out entries < 0.25, and row-normalize (eps=1e-6).",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((8192, 64), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(logits):
    s = torch.sigmoid(logits.float())
    s = torch.where(s >= 0.25, s, torch.zeros_like(s))
    return (s / (s.sum(dim=-1, keepdim=True) + 1e-6)).to(torch.float32)
""",
    ),
    _tp(
        "tr_moe_10_residual_scale_drop_free",
        "moe_epilogues",
        "LayerScale Residual Add (x + gamma * y)",
        "Compute x + gamma * y where gamma is [2048] fp32 and x, y are [4096, 2048] bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((2048,), device=device, dtype=torch.float32, generator=g) * 0.1,
    )
def reference_fn(x, y, gamma):
    return (x.float() + gamma * y.float()).to(x.dtype)
""",
    ),
    _tp(
        "tr_moe_11_block_sum_norm",
        "moe_epilogues",
        "4-Block Uniform Residual Mix + RMSNorm",
        "Average 4 blocks V [4, 2048, 2048] bf16 and apply RMSNorm with weight w [2048].",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4, 2048, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(V, w):
    h = V.float().mean(dim=0)
    return (h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(V.dtype)
""",
    ),
    _tp(
        "tr_moe_12_token_scatter_add_2d",
        "moe_epilogues",
        "Row-wise Softmax Attention Pooling Over 4 Views",
        "Given V [4, 2048, 1024] bf16 and per-token weights w [4, 2048] fp32, return softmax(w, dim=0) weighted sum over dim=0.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4, 2048, 1024), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4, 2048), device=device, dtype=torch.float32, generator=g),
    )
def reference_fn(V, w):
    a = torch.softmax(w, dim=0)
    return (V.float() * a.unsqueeze(-1)).sum(dim=0).to(V.dtype)
""",
    ),
    # --- Quantization (12 disjoint ops) ---
    _tp(
        "tr_quant_01_asym_uint8_quant",
        "quantization",
        "Per-Row Asymmetric UINT8 Quantization",
        "Quantize x [4096, 2048] bf16 to uint8 per row: scale=(max-min)/255, q=round((x-min)/scale).",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(x):
    xf = x.float()
    mn = xf.amin(dim=-1, keepdim=True)
    mx = xf.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / 255.0).clamp_min(1e-8)
    q = torch.clamp(torch.round((xf - mn) / scale), 0.0, 255.0).to(torch.uint8)
    return q, scale.squeeze(-1), mn.squeeze(-1)
""",
        rtol=1e-2,
        atol=1.0,
    ),
    _tp(
        "tr_quant_02_asym_uint8_dequant",
        "quantization",
        "Per-Row Asymmetric UINT8 Dequantization",
        "Dequantize uint8 [4096, 2048] with scale [4096] and zero_min [4096] -> bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randint(0, 256, (4096, 2048), device=device, dtype=torch.uint8, generator=g),
        torch.rand((4096,), device=device, dtype=torch.float32, generator=g) * 0.05 + 1e-3,
        torch.randn((4096,), device=device, dtype=torch.float32, generator=g),
    )
def reference_fn(q, scale, mn):
    return (q.float() * scale.unsqueeze(-1) + mn.unsqueeze(-1)).to(torch.bfloat16)
""",
    ),
    _tp(
        "tr_quant_03_group64_int8_quant",
        "quantization",
        "Group-64 Symmetric INT8 Quantization",
        "Quantize [4096, 2048] bf16 in groups of 64 along dim=-1 to int8 + fp32 scales [4096, 32].",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(x):
    N, D = x.shape
    xg = x.float().view(N, D // 64, 64)
    s = (xg.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(xg / s), -127.0, 127.0).to(torch.int8).view(N, D)
    return q, s.squeeze(-1)
""",
        rtol=1e-2,
        atol=1.0,
    ),
    _tp(
        "tr_quant_04_group64_int8_dequant",
        "quantization",
        "Group-64 INT8 Dequantize + Residual",
        "Dequantize int8 [4096, 2048] with group-64 scales [4096, 32] and add residual bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randint(-127, 128, (4096, 2048), device=device, dtype=torch.int8, generator=g),
        torch.rand((4096, 32), device=device, dtype=torch.float32, generator=g) * 0.05 + 1e-3,
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(q, scale, res):
    N, D = q.shape
    dq = (q.float().view(N, D // 64, 64) * scale.unsqueeze(-1)).view(N, D)
    return (dq + res.float()).to(torch.bfloat16)
""",
    ),
    _tp(
        "tr_quant_05_per_col_int8_dequant",
        "quantization",
        "Per-Column INT8 Dequantize + Bias",
        "Dequantize int8 [4096, 2048] using per-column scale [2048] and bias [2048] -> bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randint(-127, 128, (4096, 2048), device=device, dtype=torch.int8, generator=g),
        torch.rand((2048,), device=device, dtype=torch.float32, generator=g) * 0.05 + 1e-3,
        torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(q, scale, bias):
    return (q.float() * scale.unsqueeze(0) + bias.float().unsqueeze(0)).to(torch.bfloat16)
""",
    ),
    _tp(
        "tr_quant_06_fp8_e5m2_quant",
        "quantization",
        "Per-Row FP8 E5M2 Quantization",
        "Quantize [4096, 2048] bf16 to float8_e5m2 per row with scale = clamp(amax / 57344.0, min=1e-12).",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(x):
    xf = x.float()
    s = (xf.abs().amax(dim=-1, keepdim=True) / 57344.0).clamp_min(1e-12)
    c = (xf / s).clamp(-57344.0, 57344.0).to(torch.float8_e5m2)
    return c, s
""",
        rtol=5e-2,
        atol=5e-2,
    ),
    _tp(
        "tr_quant_07_ternary_bitnet_quant",
        "quantization",
        "BitNet-1.58b Per-Row Ternary Quantize",
        "Compute scale = mean(|x|) per row (clamped >=1e-6) and round(clamp(x / scale, -1, 1)) -> int8.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(x):
    xf = x.float()
    s = xf.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
    q = torch.clamp(torch.round(xf / s), -1.0, 1.0).to(torch.int8)
    return q, s.squeeze(-1)
""",
        rtol=1e-2,
        atol=1.0,
    ),
    _tp(
        "tr_quant_08_int8_absmax_scale_only",
        "quantization",
        "Per-Row Absmax + RMS Statistics",
        "For x [4096, 4096] bf16 return both per-row absmax and per-row RMS in fp32 in one pass.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(x):
    xf = x.float()
    return xf.abs().amax(dim=-1), torch.sqrt(xf.pow(2).mean(dim=-1) + 1e-6)
""",
    ),
    _tp(
        "tr_quant_09_fp8_e4m3_dequant_silu",
        "quantization",
        "Per-Row FP8 E4M3 Dequantize + SiLU",
        "Dequantize float8_e4m3fn [4096, 2048] with row scale [4096, 1] and apply SiLU -> bf16.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((4096, 2048), device=device, dtype=torch.float32, generator=g)
    s = (x.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
    c = (x / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (c, s)
def reference_fn(codes, scale):
    return F.silu(codes.float() * scale).to(torch.bfloat16)
""",
    ),
    _tp(
        "tr_quant_10_clamp_fp16_cast",
        "quantization",
        "Clamped FP32 -> FP16 Safe Cast + Scale",
        "Scale x [8192, 2048] fp32 by 0.5, clamp to [-65504, 65504], and cast to float16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((8192, 2048), device=device, dtype=torch.float32, generator=g) * 100.0,)
def reference_fn(x):
    return (x * 0.5).clamp(-65504.0, 65504.0).to(torch.float16)
""",
    ),
    _tp(
        "tr_quant_11_int4_sym_pack",
        "quantization",
        "Symmetric INT4 Pack Into UINT8",
        "Pack adjacent pairs of int8 values in [-8, 7] from [2048, 4096] into uint8 [2048, 2048] by adding 8.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randint(-8, 8, (2048, 4096), device=device, dtype=torch.int8, generator=g),)
def reference_fn(q):
    u = (q.to(torch.int16) + 8).to(torch.uint8)
    lo = u[:, 0::2] & 0x0F
    hi = (u[:, 1::2] & 0x0F) << 4
    return (lo | hi).contiguous()
""",
        rtol=0.0,
        atol=0.0,
    ),
    _tp(
        "tr_quant_12_block64_fp8_dequant",
        "quantization",
        "64x64 Blockwise FP8 E4M3 -> BF16 Dequant",
        "Dequantize [2048, 2048] float8_e4m3fn with 64x64 block scales [32, 32] bf16 -> bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((2048, 2048), device=device, dtype=torch.float32, generator=g)
    xb = x.view(32, 64, 32, 64)
    s = (xb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12).to(torch.bfloat16)
    c = (xb / s.float()[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(2048, 2048)
    return (c, s)
def reference_fn(codes, scale):
    return (codes.float().view(32, 64, 32, 64) * scale.float()[:, None, :, None]).to(torch.bfloat16).view(2048, 2048)
""",
    ),
    # --- Optimizers, Reductions & Losses (12 disjoint ops) ---
    _tp(
        "tr_opt_01_sgd_momentum",
        "optim_losses",
        "Fused SGD with Momentum + Weight Decay",
        "v_new = 0.9*v + (g + 0.01*p), p_new = p - 1e-3 * v_new on [8M] tensors.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    N = 8 * 1024 * 1024
    return (
        torch.randn((N,), device=device, dtype=torch.float32, generator=g),
        torch.randn((N,), device=device, dtype=torch.bfloat16, generator=g) * 0.1,
        torch.randn((N,), device=device, dtype=torch.float32, generator=g) * 0.01,
    )
def reference_fn(p, grad, v):
    v_new = 0.9 * v + (grad.float() + 0.01 * p)
    p_new = p - 1e-3 * v_new
    return p_new, v_new
""",
        rtol=1e-4,
        atol=1e-5,
    ),
    _tp(
        "tr_opt_02_rmsprop_step",
        "optim_losses",
        "Fused RMSprop Step",
        "v_new = 0.99*v + 0.01*g^2, p_new = p - 1e-3 * g / (sqrt(v_new) + 1e-8).",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    N = 8 * 1024 * 1024
    return (
        torch.randn((N,), device=device, dtype=torch.float32, generator=g),
        torch.randn((N,), device=device, dtype=torch.bfloat16, generator=g) * 0.1,
        torch.rand((N,), device=device, dtype=torch.float32, generator=g) * 0.01 + 1e-6,
    )
def reference_fn(p, grad, v):
    gf = grad.float()
    v_new = 0.99 * v + 0.01 * gf * gf
    p_new = p - 1e-3 * gf / (torch.sqrt(v_new) + 1e-8)
    return p_new, v_new
""",
        rtol=1e-4,
        atol=1e-5,
    ),
    _tp(
        "tr_opt_03_adagrad_step",
        "optim_losses",
        "Fused Adagrad Step",
        "acc_new = acc + g^2, p_new = p - 1e-2 * g / (sqrt(acc_new) + 1e-8).",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    N = 8 * 1024 * 1024
    return (
        torch.randn((N,), device=device, dtype=torch.float32, generator=g),
        torch.randn((N,), device=device, dtype=torch.bfloat16, generator=g) * 0.1,
        torch.rand((N,), device=device, dtype=torch.float32, generator=g) * 0.1 + 1e-4,
    )
def reference_fn(p, grad, acc):
    gf = grad.float()
    acc_new = acc + gf * gf
    p_new = p - 1e-2 * gf / (torch.sqrt(acc_new) + 1e-8)
    return p_new, acc_new
""",
        rtol=1e-4,
        atol=1e-5,
    ),
    _tp(
        "tr_opt_04_huber_loss",
        "optim_losses",
        "Fused Huber Loss (delta=1.0)",
        "Compute mean Huber loss (delta=1.0) between pred and target [4096, 2048] bf16 -> fp32 scalar.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(pred, target):
    return F.huber_loss(pred.float(), target.float(), delta=1.0)
""",
    ),
    _tp(
        "tr_opt_05_bce_with_logits",
        "optim_losses",
        "Fused Binary Cross-Entropy With Logits",
        "Compute numerically stable mean BCE-with-logits over [4096, 2048] bf16 -> fp32 scalar.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randint(0, 2, (4096, 2048), device=device, dtype=torch.float32, generator=g),
    )
def reference_fn(logits, targets):
    return F.binary_cross_entropy_with_logits(logits.float(), targets)
""",
    ),
    _tp(
        "tr_opt_06_kl_div_logits",
        "optim_losses",
        "Fused KL Divergence From Teacher/Student Logits",
        "Compute mean row KL(softmax(t) || softmax(s)) over [1024, 4096] bf16 -> fp32 scalar.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((1024, 4096), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((1024, 4096), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(student_logits, teacher_logits):
    lt = torch.log_softmax(teacher_logits.float(), dim=-1)
    ls = torch.log_softmax(student_logits.float(), dim=-1)
    pt = torch.exp(lt)
    return (pt * (lt - ls)).sum(dim=-1).mean()
""",
    ),
    _tp(
        "tr_opt_07_dpo_loss",
        "optim_losses",
        "Fused DPO Preference Loss (beta=0.1)",
        "Compute mean -log_sigmoid(0.1 * ((pi_w - ref_w) - (pi_l - ref_l))) over [65536] fp32.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return tuple(torch.randn((65536,), device=device, dtype=torch.float32, generator=g) * 5.0 for _ in range(4))
def reference_fn(pi_w, ref_w, pi_l, ref_l):
    margin = (pi_w - ref_w) - (pi_l - ref_l)
    return (-F.logsigmoid(0.1 * margin)).mean()
""",
        rtol=1e-4,
        atol=1e-4,
    ),
    _tp(
        "tr_opt_08_focal_bce_loss",
        "optim_losses",
        "Fused Binary Focal Loss (gamma=2.0)",
        "Compute mean binary focal loss with gamma=2.0 from logits [4096, 1024] bf16 and binary targets.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 1024), device=device, dtype=torch.bfloat16, generator=g),
        torch.randint(0, 2, (4096, 1024), device=device, dtype=torch.float32, generator=g),
    )
def reference_fn(logits, targets):
    lf = logits.float()
    bce = F.binary_cross_entropy_with_logits(lf, targets, reduction='none')
    pt = torch.exp(-bce)
    return (((1.0 - pt) ** 2.0) * bce).mean()
""",
    ),
    _tp(
        "tr_opt_09_mse_l1_combined",
        "optim_losses",
        "Fused 0.5*MSE + 0.5*L1 Loss",
        "Compute 0.5*mean((a-b)^2) + 0.5*mean(|a-b|) over [4096, 2048] bf16 -> fp32 scalar.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(a, b):
    d = a.float() - b.float()
    return 0.5 * (d * d).mean() + 0.5 * d.abs().mean()
""",
    ),
    _tp(
        "tr_opt_10_row_variance",
        "optim_losses",
        "Per-Row Mean + Variance Single-Pass Reduction",
        "Compute per-row (mean, var) of x [4096, 4096] bf16 in fp32 in one pass.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(x):
    xf = x.float()
    m = xf.mean(dim=-1)
    v = (xf - m.unsqueeze(-1)).pow(2).mean(dim=-1)
    return m, v
""",
    ),
    _tp(
        "tr_opt_11_grad_value_clip",
        "optim_losses",
        "Fused Elementwise Value-Clip + Scale",
        "Clamp grad [16M] bf16 to [-1.0, 1.0], multiply by 0.5, and cast to fp32.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((16 * 1024 * 1024,), device=device, dtype=torch.bfloat16, generator=g) * 2.0,)
def reference_fn(grad):
    return grad.float().clamp(-1.0, 1.0) * 0.5
""",
        rtol=1e-4,
        atol=1e-4,
    ),
    _tp(
        "tr_opt_12_infonce_diag",
        "optim_losses",
        "Fused Diagonal InfoNCE / Contrastive Loss (temp=0.07)",
        "Given similarity matrix S [2048, 2048] bf16, compute mean cross-entropy against diagonal targets arange(2048) with temp=0.07.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((2048, 2048), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(S):
    targets = torch.arange(S.shape[0], device=S.device, dtype=torch.int64)
    return F.cross_entropy(S.float() / 0.07, targets)
""",
    ),
    # --- Hard MoE, Quantization & Multi-Pass Ops (12 extra high-signal disjoint training ops) ---
    _tp(
        "tr_hard_01_moe_gather_k4",
        "moe_epilogues",
        "MoE Permuted Token Gather (K=4)",
        "Gather rows from hidden [4096, 1536] bf16 using permuted token indices perm [4096*4] where token_id = perm // 4.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 1536), device=device, dtype=torch.bfloat16, generator=g),
        torch.randperm(4096 * 4, device=device, generator=g),
    )
def reference_fn(x, perm):
    return x.index_select(0, perm // 4)
""",
    ),
    _tp(
        "tr_hard_02_moe_combine_k4_inv",
        "moe_epilogues",
        "MoE FP32-Accumulated Weighted Combine (K=4)",
        "Given y [2048*4, 1536] bf16, inv_perm [2048, 4], weights w [2048, 4] fp32, compute sum_k w[n,k]*y[inv_perm[n,k]] -> bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    N, K, H = 2048, 4, 1536
    return (
        torch.randn((N * K, H), device=device, dtype=torch.bfloat16, generator=g),
        torch.randperm(N * K, device=device, generator=g).view(N, K),
        torch.softmax(torch.randn((N, K), device=device, dtype=torch.float32, generator=g), dim=-1),
    )
def reference_fn(y, inv_perm, w):
    N, K = inv_perm.shape
    g = y[inv_perm.reshape(-1)].view(N, K, -1).float()
    return (g * w.unsqueeze(-1)).sum(dim=1).to(y.dtype)
""",
    ),
    _tp(
        "tr_hard_03_block_attn_res_k4",
        "moe_epilogues",
        "Block Attention Residual (K=4 Blocks)",
        "Given V [4, 2048, 1536] bf16 and query q [1536] fp32, compute softmax_k(RMSNorm(V[k]).q) weighted sum over k.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4, 2048, 1536), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((1536,), device=device, dtype=torch.float32, generator=g),
    )
def reference_fn(V, q):
    Vf = V.float()
    Vn = Vf * torch.rsqrt(Vf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    w = torch.softmax(torch.einsum('knd,d->kn', Vn, q), dim=0)
    return (Vf * w.unsqueeze(-1)).sum(dim=0).to(V.dtype)
""",
    ),
    _tp(
        "tr_hard_04_multi_query_res_m2",
        "moe_epilogues",
        "Multi-Query Attention Residual (K=4, M=2)",
        "Given V [4, 2048, 1024] bf16 and Q [2, 1024] fp32, compute M=2 attention-weighted block mixtures -> [2048, 2, 1024] bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4, 2048, 1024), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((2, 1024), device=device, dtype=torch.float32, generator=g),
    )
def reference_fn(V, Q):
    Vf = V.float()
    Vn = Vf * torch.rsqrt(Vf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    w = torch.softmax(torch.einsum('knd,md->mkn', Vn, Q), dim=1)
    return torch.einsum('mkn,knd->nmd', w, Vf).to(V.dtype)
""",
    ),
    _tp(
        "tr_hard_05_sigmoid_top4_bias_router",
        "moe_epilogues",
        "Sigmoid + Bias Top-4 Router (64 Experts)",
        "s=sigmoid(logits [8192,64]), pick top-4 by (s+bias), gather s, normalize by sum -> (vals fp32, idx int64).",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((8192, 64), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((64,), device=device, dtype=torch.float32, generator=g) * 0.1,
    )
def reference_fn(logits, bias):
    s = torch.sigmoid(logits.float())
    _, idx = torch.topk(s + bias.unsqueeze(0), k=4, dim=-1)
    v = torch.gather(s, -1, idx)
    return (v / (v.sum(dim=-1, keepdim=True) + 1e-8)).to(torch.float32), idx.to(torch.int64)
""",
    ),
    _tp(
        "tr_hard_06_uint8_nibble_unpack_g32",
        "quantization",
        "Packed UINT8 Dual-INT4 Unpack + Group-32 Scale",
        "Unpack low/high 4-bit nibbles from packed [2048, 1024] uint8, subtract 8, multiply by group-32 scale [2048, 64] -> bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randint(0, 256, (2048, 1024), device=device, dtype=torch.uint8, generator=g),
        torch.rand((2048, 64), device=device, dtype=torch.float32, generator=g) * 0.1 + 1e-3,
    )
def reference_fn(packed, scale):
    M, hN = packed.shape
    lo = (packed & 0x0F).to(torch.float32) - 8.0
    hi = ((packed >> 4) & 0x0F).to(torch.float32) - 8.0
    u = torch.stack([lo, hi], dim=-1).view(M, hN * 2)
    return (u.view(M, -1, 32) * scale.unsqueeze(-1)).view(M, hN * 2).to(torch.bfloat16)
""",
    ),
    _tp(
        "tr_hard_07_lut16_group_dequant",
        "quantization",
        "4-Bit 16-Entry LUT Dequantize + Bias",
        "Index 16-entry fp32 LUT with low/high nibbles of packed [2048, 1024] uint8, multiply by scale [2048, 1], add bias [2048] -> bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randint(0, 256, (2048, 1024), device=device, dtype=torch.uint8, generator=g),
        torch.linspace(-1.0, 1.0, 16, device=device, dtype=torch.float32),
        torch.rand((2048, 1), device=device, dtype=torch.float32, generator=g) * 0.5 + 0.05,
        torch.randn((2048,), device=device, dtype=torch.bfloat16, generator=g) * 0.1,
    )
def reference_fn(packed, lut, scale, bias):
    M, hN = packed.shape
    lo = lut[(packed & 0x0F).long()]
    hi = lut[((packed >> 4) & 0x0F).long()]
    out = torch.stack([lo, hi], dim=-1).view(M, hN * 2) * scale + bias.float().unsqueeze(0)
    return out.to(torch.bfloat16)
""",
    ),
    _tp(
        "tr_hard_08_block64_fp8_quant",
        "quantization",
        "64x64 Blockwise FP8 E4M3 Quantization",
        "Quantize [2048, 2048] bf16 to float8_e4m3fn with 64x64 block scales [32, 32] bf16.",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((2048, 2048), device=device, dtype=torch.bfloat16, generator=g),)
def reference_fn(x):
    xb = x.float().view(32, 64, 32, 64)
    s = (xb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
    c = (xb / s[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(2048, 2048)
    return c, s.to(torch.bfloat16)
""",
        rtol=5e-2,
        atol=5e-2,
    ),
    _tp(
        "tr_hard_09_channel_smooth_fp8",
        "quantization",
        "SmoothQuant Channel Scale + Per-Row FP8 E4M3 Quant",
        "Scale x [4096, 2048] bf16 by smooth [2048] fp32, then per-row FP8 E4M3 quantize -> (codes, scale).",
        """
import torch
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g),
        torch.rand((2048,), device=device, dtype=torch.float32, generator=g) + 0.5,
    )
def reference_fn(x, smooth):
    xs = x.float() * smooth.unsqueeze(0)
    s = (xs.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
    c = (xs / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return c, s
""",
        rtol=5e-2,
        atol=5e-2,
    ),
    _tp(
        "tr_hard_10_softcapped_geglu",
        "norms_activations",
        "Softcapped GEGLU Activation (cap=8.0)",
        "Compute gelu(8*tanh(a/8), tanh) * (8*tanh(b/8)) on [4096, 3072] bf16.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g) * 3.0,
        torch.randn((4096, 3072), device=device, dtype=torch.bfloat16, generator=g) * 3.0,
    )
def reference_fn(a, b):
    ga = 8.0 * torch.tanh(a.float() / 8.0)
    gb = 8.0 * torch.tanh(b.float() / 8.0)
    return (F.gelu(ga, approximate='tanh') * gb).to(a.dtype)
""",
    ),
    _tp(
        "tr_hard_11_vocab_ce_chunk",
        "optim_losses",
        "Large-Vocab Cross-Entropy (V=16384, ignore=-100)",
        "Compute mean cross-entropy over logits [1024, 16384] bf16 and targets [1024] with ignore_index=-100.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((1024, 16384), device=device, dtype=torch.bfloat16, generator=g)
    targets = torch.randint(0, 16384, (1024,), device=device, dtype=torch.int64, generator=g)
    targets[::12] = -100
    return (logits, targets)
def reference_fn(logits, targets):
    return F.cross_entropy(logits.float(), targets, ignore_index=-100)
""",
    ),
    _tp(
        "tr_hard_12_groupnorm16_gelu",
        "norms_activations",
        "GroupNorm (16 Groups) + Tanh-GELU",
        "Apply GroupNorm (16 groups, eps=1e-5, affine w/b) to [16, 256, 256] bf16 followed by tanh GELU.",
        """
import torch, torch.nn.functional as F
def get_inputs(seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((16, 256, 256), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((256,), device=device, dtype=torch.bfloat16, generator=g),
        torch.randn((256,), device=device, dtype=torch.bfloat16, generator=g),
    )
def reference_fn(x, w, b):
    y = F.group_norm(x.float(), 16, w.float(), b.float(), eps=1e-5)
    return F.gelu(y, approximate='tanh').to(x.dtype)
""",
    ),
]
