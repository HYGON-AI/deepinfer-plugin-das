# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SGLang bdb08e8 DSparkV4MarkovHead default W2 rounding boundary."""
import torch


def logits(hidden, weight, out_acc=None):
    if (hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or hidden.ndim != 2 or weight.ndim != 2
            or hidden.shape[1] != weight.shape[1]):
        raise ValueError("DSpark Markov W2 requires a bias-free BF16 matrix product")
    # SG project_bias / BuildStepLocal rounds the GEMM output to BF16 before
    # adding the base logits in FP32. A GEMM C accumulator skips this boundary.
    correction = torch.mm(hidden, weight.T)
    if out_acc is None:
        return correction.float()
    if out_acc.dtype != torch.float32 or out_acc.shape != correction.shape:
        raise ValueError("DSpark Markov base logits must have matching FP32 shape")
    # The per-step view may be strided. Keep the upstream-owned output storage
    # so captured draft Graph replay and subsequent sampling see the same data.
    return torch.add(out_acc, correction, out=out_acc)
