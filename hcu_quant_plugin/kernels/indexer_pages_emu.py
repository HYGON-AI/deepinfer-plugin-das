# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch


def context_lengths(end, start):
    return (end - start).clamp_min(0).contiguous()


def pair_ids(starts, rows):
    starts = torch.cummax(starts, 0).values
    return (starts + ((rows - starts) // 2) * 2).contiguous()


def native_pair_ids(starts, ks):
    starts = torch.cummax(starts, 0).values
    rows = torch.arange(ks.shape[0], dtype=torch.int32, device=ks.device)
    return (starts + ((rows - starts) // 2) * 2).contiguous()
