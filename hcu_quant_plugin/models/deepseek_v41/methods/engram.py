"""Bind the single-model owned-row lookup through the existing Engram surface."""
import hashlib
import inspect
from hcu_quant_plugin.integrations.bindings import bind

_REPORT = None


def install():
    global _REPORT
    if _REPORT is not None:
        return _REPORT
    import deep_ep
    from deepinfer.model_executor.models.deepseek import DeepseekModel
    from hcu_quant_plugin.integrations.engram_fetch import fetch

    cls = deep_ep.EngramBuffer
    digest = hashlib.sha256(inspect.getsource(cls.fetch).strip().encode()).hexdigest()
    if digest != 'bd956d60ad42aefbb5c18dac4b36a27d8de68e7862613c0a46baa5e0c88f158f':
        raise RuntimeError('Engram optimization requires the pinned RCCL adapter fetch')
    bind(cls, 'fetch', fetch)
    original_forward = DeepseekModel.forward

    def forward(model, kv_caches, input_metadata, hidden_states=None, dflash=None):
        runtime = model.engram_runtime
        buffer = None if runtime is None else runtime._buffer
        if buffer is None:
            return original_forward(model, kv_caches, input_metadata, hidden_states, dflash)
        previous = getattr(buffer, 'hcu_fetch_capacity', None)
        # The scheduler votes on prompt/decode across DP ranks. Graph sizes
        # can differ by rank, so use the common configured decode limit, not
        # this rank's tensor length. Capture and warmup see the same metadata.
        buffer.hcu_fetch_capacity = (buffer.config[2] if input_metadata.is_prompt
                                     else int(model.cfg.max_num_decoding_tokens))
        try:
            return original_forward(model, kv_caches, input_metadata, hidden_states, dflash)
        finally:
            buffer.hcu_fetch_capacity = previous

    bind(DeepseekModel, 'forward', forward)
    _REPORT = {'original_fetch_sha256': digest,
               'binding': cls.__module__ + '.' + cls.__name__ + '.fetch',
               'provider': 'hcu_quant_plugin.integrations.engram_fetch.fetch',
               'lookup': 'masked owned-row byte loads; fetched FP8 embedding plus indexed scales restored to BF16 before projection',
               'transport': 'phase-specific capacity uint8 MAX reduce-scatter and query all-gather',
               'capacity': 'prefill configured maximum; decode common max_num_decoding_tokens on every rank',
               'status': 'candidate; full-model and Graph regression required'}
    return _REPORT
