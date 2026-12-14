# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import random


def static_nearest(physical_to_logical, logical_experts, ep_size, ranks_per_node, seed=42):
    if ep_size <= 0 or ranks_per_node <= 0 or ep_size % ranks_per_node:
        raise ValueError('Static expert dispatch requires uniform contiguous node ranks')
    if not physical_to_logical or logical_experts <= 0:
        raise ValueError('Static expert dispatch requires a nonempty expert layout')
    physical_experts = len(physical_to_logical[0])
    if not physical_experts or physical_experts % ep_size:
        raise ValueError('Physical experts must be evenly sharded across EP ranks')
    local_experts = physical_experts // ep_size
    node_experts = local_experts * ranks_per_node
    result = [[[-1] * logical_experts for _ in physical_to_logical] for _ in range(ep_size)]
    rng = random.Random(seed)
    for layer, layout in enumerate(physical_to_logical):
        if len(layout) != physical_experts:
            raise ValueError('All layers in an expert layout group must have the same capacity')
        replicas = [[] for _ in range(logical_experts)]
        for physical, logical in enumerate(layout):
            if not 0 <= logical < logical_experts:
                raise ValueError('Physical expert maps outside the logical expert range')
            replicas[logical].append(physical)
        for logical, candidates in enumerate(replicas):
            if not candidates:
                raise ValueError('Every logical expert must have a physical replica')
            remaining = []
            for rank in range(ep_size):
                nearby = [v for v in candidates if v // local_experts == rank]
                same_node = [v for v in candidates if v // node_experts == rank // ranks_per_node]
                if len(candidates) == 1:
                    chosen = candidates[0]
                elif nearby:
                    chosen = nearby[0]
                elif 0 < len(same_node) < len(candidates):
                    chosen = same_node[0]
                else:
                    remaining.append(rank)
                    continue
                result[rank][layer][logical] = chosen
            if remaining:
                quotient, remainder = divmod(len(remaining), len(candidates))
                choices = candidates * quotient + rng.sample(candidates, k=remainder)
                rng.shuffle(choices)
                for rank, chosen in zip(remaining, choices, strict=True):
                    result[rank][layer][logical] = chosen
    return result
