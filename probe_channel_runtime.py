# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Finite manual kernel/graph probe, separate from model and performance acceptance."""

import json
import time

import torch

from hcu_adapter.kernels.gemm_emu import dequantize_fp8
from hcu_adapter.kernels.quant_emu import per_token_cast
from hcu_quant_plugin.kernels.grouped_channel_fp8_triton import channel_gemm


def cast(x):
    return per_token_cast(x, 'e4m3', 32, round_sf=True,
                          use_tma_aligned_col_major_sf=True, use_packed_ue8m0=True)


def compare(output, reference):
    rel = (output.double() - reference).norm() / reference.norm().clamp_min(1e-20)
    if not torch.isfinite(output).all() or float(rel) > .004:
        raise AssertionError(('Channel GEMM numerical mismatch', float(rel)))
    return float(rel)


def main():
    torch.manual_seed(20261023)
    records = []
    for groups, m, n, k in [(1, 17, 192, 256), (2, 256, 192, 256), (2, 256, 4608, 5120)]:
        dense = groups == 1
        x = torch.randn(m, k, dtype=torch.bfloat16, device='cuda')
        a = cast(x)
        shape = (n, k) if dense else (groups, n, k)
        w = torch.randn(shape, dtype=torch.bfloat16, device='cuda').to(torch.float8_e4m3fn)
        scale = torch.rand((groups * n, 1), dtype=torch.float32, device='cuda') + 0.5
        if not dense:
            w = w.reshape(groups, n, k)
            scale = scale.reshape(groups, n, 1)
        output = torch.empty(m, n, dtype=torch.bfloat16, device='cuda')
        layout = None if dense else torch.tensor([3, 133], dtype=torch.int32, device='cuda')
        c = torch.randn_like(output) if dense else None

        def run():
            channel_gemm(a, w, scale, output, layout=layout, accumulator=c)

        def reference():
            decoded = dequantize_fp8(a[0], a[1], 1, 32, torch.float32).double()
            result = torch.zeros(m, n, dtype=torch.float64, device='cuda')
            if dense:
                result = (decoded @ w.double().T) * scale.double().T + c.double()
            else:
                ends = layout.cpu().tolist()
                starts = [0] + [(e + 127) // 128 * 128 for e in ends[:-1]]
                for g, (start, end) in enumerate(zip(starts, ends)):
                    result[start:end] = (decoded[start:end] @ w[g].double().T) * scale[g].double().T
            return result

        run()
        eager = compare(output, reference())
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        updated = cast(torch.randn_like(x))
        a[0].copy_(updated[0]); a[1].copy_(updated[1])
        scale.mul_(1.125)
        if layout is not None:
            layout.copy_(torch.tensor([5, 131], dtype=torch.int32, device='cuda'))
        if c is not None:
            c.add_(.25)
        graph.replay()
        torch.cuda.synchronize()
        changed = compare(output, reference())
        started = time.perf_counter()
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        records.append({'shape': [groups, m, n, k], 'eager_relative_l2': eager,
                        'changed_graph_relative_l2': changed,
                        'graph_replay_seconds': (time.perf_counter() - started) / 5})
        print(json.dumps(records[-1]), flush=True)
    print('CHANNEL_KERNEL_PROBE_PASS', len(records), flush=True)


if __name__ == '__main__':
    main()
