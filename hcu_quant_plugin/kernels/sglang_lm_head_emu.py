# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SGLang default unquantized HCU LM-head output boundary."""
import torch


def logits(hidden, weight, vocab_size, *, out=None):
    if (hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or hidden.ndim != 2 or weight.ndim != 2
            or weight.shape != (vocab_size, hidden.shape[1])
            or not hidden.is_cuda or weight.device != hidden.device):
        raise ValueError('SGLang target LM head requires BF16 hidden and vocabulary weights')
    # bdb08e8 LogitsProcessor._compute_lm_head with enable_lm_head_fp32=False,
    # followed by its FP32 logits exposure. Do not silently keep FP32 GEMM output.
    result = torch.mm(hidden, weight.T).float()
    if out is not None:
        if out.shape != result.shape or out.dtype != torch.float32 or out.device != hidden.device:
            raise ValueError('SGLang target LM head out buffer must match FP32 [M, V]')
        out.copy_(result)
        return out
    return result
