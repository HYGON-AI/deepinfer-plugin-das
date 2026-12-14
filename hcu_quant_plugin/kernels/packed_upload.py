# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch


def upload(tensors):
    offsets = []
    size = 0
    for tensor in tensors:
        if tensor is None:
            offsets.append(None)
            continue
        if tensor.device.type != 'cpu' or not tensor.is_contiguous():
            raise ValueError('Packed metadata requires contiguous CPU tensors')
        size = (size + 7) // 8 * 8
        offsets.append(size)
        size += tensor.numel() * tensor.element_size()
    host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    for tensor, offset in zip(tensors, offsets):
        if tensor is not None:
            raw = tensor.reshape(-1).view(torch.uint8)
            host[offset:offset + raw.numel()].copy_(raw)
    device = host.cuda(non_blocking=True)
    return [None if tensor is None else
            device[offset:offset + tensor.numel() * tensor.element_size()]
            .view(tensor.dtype).view(tensor.shape)
            for tensor, offset in zip(tensors, offsets)]
