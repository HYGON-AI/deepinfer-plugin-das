# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch


def logits(x, weight):
    if weight.dtype == torch.bfloat16:
        # Pinned bdb08e8 _linear_bf16_fp32_cublas deliberately preserves
        # the HCU BF16 output rounding before converting logits to FP32.
        return torch.mm(x.to(weight.dtype), weight.T).float()
    return torch.mm(x.float(), weight.float().T)
