# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Lossless layout moves for already serialized channel-FP8 weights."""


def permute_q_rows(weight, scale, heads, head_dim):
    import torch

    if weight.shape[0] != heads * head_dim or head_dim % 16 or tuple(scale.shape) != (weight.shape[0], 1):
        raise ValueError('Invalid channel Q layout')
    moved = weight.view(torch.uint8).reshape(heads, head_dim // 16, 16, weight.shape[1])
    result = moved.permute(1, 0, 2, 3).contiguous().reshape(weight.shape).view(weight.dtype)
    scales = scale.reshape(heads, head_dim // 16, 16, 1).permute(1, 0, 2, 3).contiguous().reshape(scale.shape)
    return result, scales


def permute_wv_bf16(weight, group_size, head_dim):
    import torch

    if weight.dtype != torch.bfloat16 or head_dim != 512 or weight.shape[-1] != group_size * head_dim:
        raise ValueError('Invalid BF16 Wv layout')
    groups, rows, _ = weight.shape
    return weight.reshape(groups, rows, group_size, head_dim // 32, 32).permute(0, 1, 3, 2, 4).contiguous().reshape(weight.shape)
