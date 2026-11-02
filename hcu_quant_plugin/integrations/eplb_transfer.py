import functools
import hashlib
from pathlib import Path

from .bindings import bind
from ..kernels.eplb_transfer_emu import stage_maps

_ORIGINAL = None
_SOURCE_SHA256 = 'e86dcd3a1b54678cb28d7910461c670e42c10c1d8cafe3e766afce0a640ee71f'


def install():
    global _ORIGINAL
    if _ORIGINAL is not None:
        return
    from deepinfer.model_executor import eplb
    from deepinfer.model_executor.eplb import shuffle

    if hashlib.sha256(Path(shuffle.__file__).read_bytes()).hexdigest() != _SOURCE_SHA256:
        raise RuntimeError('Staged EPLB maps require the qualified DeepInfer shuffle source')
    original = eplb.expert_model_parallel_shuffle_inplace

    @functools.wraps(original)
    def staged(origin_global_experts_indices, experts_weight,
               current_global_experts_indices, ep):
        origin, target = stage_maps(origin_global_experts_indices,
                                    current_global_experts_indices)
        return original(origin, experts_weight, target, ep)

    bind(eplb, 'expert_model_parallel_shuffle_inplace', staged)
    _ORIGINAL = original
