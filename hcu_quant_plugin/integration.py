# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Public installation lifecycle; model-specific hooks are loaded lazily."""

_INSTALL_ERROR = None


def install(config=None):
    global _INSTALL_ERROR
    if _INSTALL_ERROR is not None:
        raise RuntimeError("Plugin installation failed; start a fresh worker") from _INSTALL_ERROR
    from .models.deepseek_v41.hooks import _install

    try:
        return _install(config)
    except Exception as error:
        _INSTALL_ERROR = error
        raise
