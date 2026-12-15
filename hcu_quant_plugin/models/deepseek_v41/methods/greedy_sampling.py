# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SGLang-style greedy selection without full-vocabulary sorting/RNG work.

The host request metadata establishes the greedy contract. No GPU tensor is
copied to the host to select a branch. Non-greedy and logprob-only calls retain the original sampler and RNG namespace.
"""
from contextvars import ContextVar
import functools
import sys
from hcu_quant_plugin.integrations.bindings import bind

_GREEDY = ContextVar('hcu_target_greedy', default=False)
_INSTALLED = False
_COUNTS = {'greedy_calls': 0, 'greedy_verify_calls': 0, 'fallback_calls': 0,
           'greedy_draft_replays': 0, 'generic_draft_replays': 0,
           'greedy_target_replays': 0, 'generic_target_replays': 0}


def install():
    global _INSTALLED
    if _INSTALLED:
        return {'provider': 'greedy argmax; existing transformed logprobs'}
    import importlib
    from deepinfer.model_executor.layers.sampler import Sampler
    from deepinfer.model_executor.sampling_inputs import SamplingKernelInputs
    from deepinfer.sampling_params import SAMPLING_EPS

    module = importlib.import_module('deepinfer.model_executor.layers.tilelang_ops.fused_sample')
    original_sample = module.fused_sample
    original_forward = Sampler.forward

    @functools.wraps(original_sample)
    def sample(logits, sampling_inputs, *, tag='default', is_verify=None,
               logprobs_out=None, candidate_token_ids_out=None, token_index=None,
               sample_position_offsets=None, sample_position_delta=0,
               last_nextn_token_logprobs=None, last_next_n_token_ids=None,
               mtp_info_read_rows=None, draft_outside_mass=None):
        if (not _GREEDY.get() or not isinstance(sampling_inputs, SamplingKernelInputs)
                or token_index is not None or draft_outside_mass is not None):
            _COUNTS['fallback_calls'] += 1
            return original_sample(
                logits, sampling_inputs, tag=tag, is_verify=is_verify,
                logprobs_out=logprobs_out,
                candidate_token_ids_out=candidate_token_ids_out,
                token_index=token_index,
                sample_position_offsets=sample_position_offsets,
                sample_position_delta=sample_position_delta,
                last_nextn_token_logprobs=last_nextn_token_logprobs,
                last_next_n_token_ids=last_next_n_token_ids,
                mtp_info_read_rows=mtp_info_read_rows,
                draft_outside_mass=draft_outside_mass)
        from hcu_quant_plugin.kernels.dspark_greedy import sample as greedy_sample

        result = greedy_sample(logits, sampling_inputs.logits.temperatures,
                               logprobs_out, candidate_token_ids_out, is_verify,
                               last_nextn_token_logprobs, last_next_n_token_ids,
                               mtp_info_read_rows)
        _COUNTS['greedy_calls'] += 1
        if last_nextn_token_logprobs is not None:
            _COUNTS['greedy_verify_calls'] += 1
        return result

    @functools.wraps(original_forward)
    def forward(self, mtp_module, embedding, hidden_states, sampler_inputs,
                main_input_metadata, nextn_kv_caches=None, seq_metadata_list=None):
        rows = seq_metadata_list or []
        target = getattr(self, 'target_sampling', None)
        force_topk = target.force_topk if target is not None else getattr(self, 'force_topk', 0)
        greedy = bool(rows) and not force_topk and all(
            not row.is_placeholder and row.sampling_params is not None
            and row.sampling_params.temperature <= SAMPLING_EPS
            and row.sampling_params.top_p == 1.0 and row.sampling_params.top_k == -1
            for row in rows)
        token = _GREEDY.set(greedy)
        try:
            return original_forward(self, mtp_module, embedding, hidden_states,
                                    sampler_inputs, main_input_metadata,
                                    nextn_kv_caches, seq_metadata_list)
        finally:
            _GREEDY.reset(token)

    for name, holder in list(sys.modules.items()):
        if name.startswith('deepinfer.') and getattr(holder, 'fused_sample', None) is original_sample:
            bind(holder, 'fused_sample', sample)
    bind(module, 'fused_sample', sample)
    bind(Sampler, 'forward', forward)
    from hcu_quant_plugin.integrations.dspark_graph import install as install_draft_graph

    install_draft_graph(_GREEDY, _COUNTS)
    _INSTALLED = True
    return {'provider': 'greedy argmax; existing transformed logprobs',
            'scope': 'all-greedy target and DSpark; generic Graph retained for non-greedy requests'}


def usage():
    from hcu_quant_plugin.kernels.dspark_greedy import usage as kernel_usage

    return {**_COUNTS, 'kernel_calls': kernel_usage()}
