"""SGLang-style greedy selection without full-vocabulary sorting/RNG work.

The host request metadata establishes the greedy contract. No GPU tensor is
copied to the host to select a branch. Non-greedy, draft and logprob-only calls
retain the original sampler, including its RNG namespace.
"""
from contextvars import ContextVar
import functools
import sys
from .integrations.bindings import bind

_GREEDY = ContextVar('hcu_target_greedy', default=False)
_INSTALLED = False
_COUNTS = {'greedy_calls': 0, 'fallback_calls': 0}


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
               logprobs_out=None, last_nextn_token_logprobs=None,
               last_next_n_token_ids=None, mtp_info_read_rows=None):
        if (not _GREEDY.get() or not isinstance(sampling_inputs, SamplingKernelInputs)
                or tag != 'default' or is_verify is not None
                or last_nextn_token_logprobs is not None
                or last_next_n_token_ids is not None or mtp_info_read_rows is not None):
            _COUNTS['fallback_calls'] += 1
            return original_sample(logits, sampling_inputs, tag=tag, is_verify=is_verify,
                                   logprobs_out=logprobs_out,
                                   last_nextn_token_logprobs=last_nextn_token_logprobs,
                                   last_next_n_token_ids=last_next_n_token_ids,
                                   mtp_info_read_rows=mtp_info_read_rows)
        # A clamped zero-temperature request has top_p=1/top_k=-1 upstream.
        # Preserve its logprob contract while matching SGLang's greedy token
        # selection (lowest vocabulary index on ties), independent of RNG seed.
        from .kernels.sglang_greedy import sample as greedy_sample

        lp, tokens = greedy_sample(logits, sampling_inputs.logits.temperatures, logprobs_out)
        _COUNTS['greedy_calls'] += 1
        return lp, tokens, None, None, None

    @functools.wraps(original_forward)
    def forward(self, mtp_module, embedding, hidden_states, sampler_inputs,
                main_input_metadata, nextn_kv_caches=None, seq_metadata_list=None):
        rows = seq_metadata_list or []
        greedy = bool(rows) and self.max_MTP_value == 0 and all(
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
    _INSTALLED = True
    return {'provider': 'greedy argmax; existing transformed logprobs',
            'scope': 'target-only all-greedy request metadata, non-greedy fallback'}


def usage():
    return dict(_COUNTS)
