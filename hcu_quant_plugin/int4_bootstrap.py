# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight Channel-INT4 worker hook. Importing this module does not import torch."""

import importlib.abc
import importlib.util
import os
import sys


class _Loader(importlib.abc.Loader):
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        return self.loader.create_module(spec) if hasattr(self.loader, 'create_module') else None

    def exec_module(self, module):
        self.loader.exec_module(module)
        from .integrations.channel_int4 import install

        install()


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != 'deepinfer.engine.llm_engine':
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


def register_worker_hook():
    if os.environ.get('HCU_INT4_CONTEXT') != '1':
        return
    if os.environ.get('HCU_QUANT_CONTEXT'):
        raise RuntimeError('Channel-INT4 and Channel-FP8 plugins cannot be installed in the same process')
    if not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
