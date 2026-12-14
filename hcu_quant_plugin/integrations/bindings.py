# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from importlib import import_module


def adapter_registry():
    try:
        return import_module("hcu_adapter.infra.registry")
    except ModuleNotFoundError as error:
        if error.name not in {"hcu_adapter.infra", "hcu_adapter.infra.registry"}:
            raise
        return import_module("hcu_adapter.registry")


def bind(owner, name, implementation):
    original = getattr(owner, name, None)
    if original is implementation:
        return original
    return adapter_registry().replace(owner, name, implementation, namespace="hcu_quant_plugin", expected=original)
