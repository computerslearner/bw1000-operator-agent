"""扩展数学参考：仅 FP32。不是已完成的优化 CUDA 实现。"""
import torch


def softmax(x):
    shifted = x - x.max(dim=-1, keepdim=True).values
    numerator = torch.exp(shifted)
    return numerator / numerator.sum(dim=-1, keepdim=True)


def rmsnorm(x, gamma, eps=1e-5):
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps) * gamma


def matmul(a, b):
    return a @ b


def residual_rmsnorm(x, residual, gamma, eps=1e-5):
    return rmsnorm(x + residual, gamma, eps)
