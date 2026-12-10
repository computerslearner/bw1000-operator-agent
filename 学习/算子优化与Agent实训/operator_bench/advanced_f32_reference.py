"""weekly-v2.0 F32/F16-RND reference functions for the three new tasks."""

import torch
import torch.nn.functional as F

EPS = 1e-5


def ref_matmul_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """OP06: direct FP32 matmul; caller explicitly configures IEEE precision."""
    return torch.matmul(a, b)


def ref_rmsnorm_f32(x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """OP04/F32-v1: explicit FP32 formula, including gamma and fixed epsilon."""
    q = (x * x).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(q + EPS) * gamma


def ref_softmax_f32(x: torch.Tensor) -> torch.Tensor:
    """OP03/F32-v1: direct FP32 softmax, without dtype conversions."""
    return torch.softmax(x, dim=-1)


def ref_layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """F32-v1 LayerNorm over the last dimension, including gamma and beta."""
    return F.layer_norm(x, (x.shape[-1],), gamma, beta, eps=EPS)


def ref_matmul_bias_silu(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """F16-RND-v1 reference with the required C and D rounding points."""
    return ref_matmul_bias_silu_stages(a, b, bias)[2]


def ref_matmul_bias_silu_stages(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor):
    """Diagnostic C, D, Y from the exact same reference computation."""
    p = torch.matmul(a.float(), b.float())
    c = p.to(torch.float16)
    d = (c.float() + bias.float()).to(torch.float16)
    z = d.float()
    y = (z * torch.sigmoid(z)).to(torch.float16)
    return c, d, y


def ref_residual_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, gamma: torch.Tensor
) -> torch.Tensor:
    """F16-RND-v1 reference with the required rounded residual U."""
    return ref_residual_rms_norm_stages(x, residual, gamma)[1]


def ref_residual_rms_norm_stages(x: torch.Tensor, residual: torch.Tensor, gamma: torch.Tensor):
    """Diagnostic U/Y from the same rounded-residual reference path."""
    u = (x.float() + residual.float()).to(torch.float16)
    v = u.float()
    q = (v * v).mean(dim=-1, keepdim=True)
    y = (v * torch.rsqrt(q + EPS) * gamma.float()).to(torch.float16)
    return u, y


REFERENCES = {
    "matmul_f32": ref_matmul_f32,
    "matmul_f32_tiled": ref_matmul_f32,
    "rmsnorm_f32": ref_rmsnorm_f32,
    "softmax_f32": ref_softmax_f32,
    "layer_norm": ref_layer_norm,
    "matmul_bias_silu": ref_matmul_bias_silu,
    "residual_rms_norm": ref_residual_rms_norm,
}


def configure_cuda_precision():
    """Apply the v2.0 NVIDIA precision contract and return the actual settings."""
    if not torch.cuda.is_available() or torch.version.hip:
        return {"backend": "non_cuda_or_hip"}
    settings = {}
    if hasattr(torch.backends, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        settings["torch.backends.fp32_precision"] = torch.backends.fp32_precision
        settings["torch.backends.cuda.matmul.fp32_precision"] = torch.backends.cuda.matmul.fp32_precision
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        settings["torch.backends.cuda.matmul.allow_tf32"] = torch.backends.cuda.matmul.allow_tf32
    reduced = "allow_fp16_reduced_precision_reduction"
    if hasattr(torch.backends.cuda.matmul, reduced):
        setattr(torch.backends.cuda.matmul, reduced, False)
        settings[f"torch.backends.cuda.matmul.{reduced}"] = getattr(torch.backends.cuda.matmul, reduced)
    accumulation = "allow_fp16_accumulation"
    if hasattr(torch.backends.cuda.matmul, accumulation):
        setattr(torch.backends.cuda.matmul, accumulation, False)
        settings[f"torch.backends.cuda.matmul.{accumulation}"] = getattr(torch.backends.cuda.matmul, accumulation)
    return settings
