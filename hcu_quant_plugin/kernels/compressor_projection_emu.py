# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch


def project(x, weight):
    if (x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]
            or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16):
        raise ValueError('Compressor projection requires BF16 matrices with matching K')
    if weight.shape[0] == 1056:
        compressed = torch.mm(x, weight[:1024].t())
        index_weights = torch.mm(x, weight[1024:].t())
        return torch.cat((compressed, index_weights), dim=-1).float()
    return torch.mm(x, weight.t()).float()
