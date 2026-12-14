# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import sys

from .bindings import bind
from ..kernels import topk_bridge as ops

def install():
    from deep_select import interface

    if ops._ORIGINAL is not None:
        return
    ops._ORIGINAL = interface.topk
    if ops._ORIGINAL.__module__ != 'hcu_adapter.kernels.deepselect_lightop':
        raise RuntimeError('Top-k bridge requires the qualified LightOp provider')
    for name, module in list(sys.modules.items()):
        if name.startswith(('deepinfer.', 'deep_select')) and getattr(module, 'topk', None) is ops._ORIGINAL:
            bind(module, 'topk', ops.topk)
