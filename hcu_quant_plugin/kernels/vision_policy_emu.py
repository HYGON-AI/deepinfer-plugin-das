# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F


def linear(x, weight, bias):
    return F.linear(x, weight, bias)


def swiglu(x, fmt):
    if x.dtype != torch.bfloat16 or fmt != 'bf16':
        raise ValueError('Vision policy requires BF16 SwiGLU')
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


def norm(x, weight, residual=None):
    summed = x if residual is None else x + residual
    return final_norm(summed, weight), summed


def final_norm(x, weight, eps=1e-6):
    value = x.float()
    value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
    return (value * weight.float()).to(x.dtype)


def rotary(q, cache, k=None, interleaved=False):
    if interleaved:
        raise ValueError('Vision policy requires half-split rotary layout')
    cos, sin = cache.chunk(2, dim=-1)
    cos, sin = cos[:, None, :], sin[:, None, :]
    for x in (q,) if k is None else (q, k):
        first, second = x.float().chunk(2, dim=-1)
        x.copy_(torch.cat([first * cos - second * sin,
                           second * cos + first * sin], dim=-1).to(x.dtype))


def rope_table(dim, size, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device='cpu') / dim))
    frequencies = torch.arange(size, dtype=torch.float32, device='cpu')[:, None] * inv
    return torch.cat([frequencies.cos(), frequencies.sin()], dim=-1).to(device)


class ProjectorLinear(torch.nn.Linear):
    def forward(self, x):
        if x.ndim != 2:
            raise ValueError('Vision projector requires a two-dimensional input')
        return F.linear(x.T.contiguous().T, self.weight, self.bias)
