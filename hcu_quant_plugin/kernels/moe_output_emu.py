# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

def merge(shared, routed, scale):
    if shared is None:
        return routed.mul_(scale)
    return shared.add_(routed, alpha=scale)
