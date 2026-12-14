# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch


def project_groups(context, weight, clamp):
    groups = weight.shape[0]
    value = context.reshape(context.shape[0], groups, weight.shape[-1])
    result = torch.einsum('tgd,grd->tgr', value, weight)
    if clamp is not None:
        result.clamp_(min=-clamp, max=clamp)
    return result
