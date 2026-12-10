"""第 1 课参考答案。先独立写 exercises/reference.py 再对照。"""
import torch


def relu(x):
    return torch.clamp_min(x, 0)


def reduce_sum(x):
    return torch.sum(x, dim=-1, keepdim=True)


def add_relu(a, b):
    return torch.relu(a + b)
