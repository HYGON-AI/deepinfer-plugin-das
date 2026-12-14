# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Pinned SGLang native BF16 shared SwiGLU; Linear owns per-token quantization."""
import torch


def activate(gate_up, limit):
    from .sglang_native_cpp import prepare

    if (gate_up.dtype != torch.bfloat16 or gate_up.ndim != 2
            or gate_up.shape[1] % 2 or gate_up.stride(1) != 1 or limit != 10.0):
        raise ValueError('Shared activation requires BF16 gate/up and clamp=10')
    output = torch.empty((gate_up.shape[0], gate_up.shape[1] // 2),
                         dtype=gate_up.dtype, device=gate_up.device)
    if gate_up.shape[0]:
        prepare().silu(gate_up, output, float(limit))
    return output
