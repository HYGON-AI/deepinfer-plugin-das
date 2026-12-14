# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch


def cumulative_lengths(seqlens, out):
    torch.cumsum(seqlens, dim=0, dtype=torch.int32, out=out)
