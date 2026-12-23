# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DeepInfer model and layer policies for HCU."""


def register():
    """Register the configured worker hook before importing the DeepInfer engine."""
    from .bootstrap import register_worker_hook
    from .int4_bootstrap import register_worker_hook as register_int4_worker_hook

    register_worker_hook()
    register_int4_worker_hook()
