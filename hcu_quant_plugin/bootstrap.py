# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight propagation to spawned workers; importing this never imports torch."""

import importlib.abc
import importlib.util
import json
import os
import sys


class _Loader(importlib.abc.Loader):
    def __init__(self, loader, config):
        self.loader, self.config = loader, config

    def create_module(self, spec):
        return self.loader.create_module(spec) if hasattr(self.loader, 'create_module') else None

    def exec_module(self, module):
        # Preserve the adapter's existing loader hook and its device-mask order.
        self.loader.exec_module(module)
        from .config import ChannelFP8Config
        from .integration import install

        install(ChannelFP8Config.from_dict(self.config))


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, config):
        self.config = config

    def find_spec(self, fullname, path=None, target=None):
        if fullname != 'deepinfer.engine.llm_engine':
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader, self.config)
        return spec


def register_worker_hook():
    value = os.environ.get('HCU_QUANT_CONTEXT')
    if not value:
        return
    from .config import ChannelFP8Config

    config = ChannelFP8Config.from_dict(json.loads(value)).to_dict()
    if not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder(config))
