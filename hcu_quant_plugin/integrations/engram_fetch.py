# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

def fetch(buffer, indices, num_qps=0, use_tma_aligned_col_major_sf=True):
    from ..kernels.engram_fetch import fetch as fetch_rows

    return fetch_rows(
        buffer.storages, buffer.sfs, buffer.config, buffer.group,
        buffer.num_ranks, buffer.rank_idx, indices,
        graph_capture_enabled=buffer.graph_capture_enabled,
        phase_capacity=getattr(buffer, 'hcu_fetch_capacity', None), num_qps=num_qps)
