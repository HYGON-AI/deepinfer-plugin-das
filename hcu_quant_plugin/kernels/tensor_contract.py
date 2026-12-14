# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Metadata-only guards for immutable model parameters and rotary tables."""


def version(tensor):
    # inference_mode tensors intentionally have no version counter. These
    # tables/parameters are immutable after loading; retain a strong reference
    # and pointer key in their owner. Ordinary tensors keep mutation detection.
    return None if tensor.is_inference() else tensor._version
