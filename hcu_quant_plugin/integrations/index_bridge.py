from .bindings import bind
from ..kernels import index_bridge_triton as ops

def install():
    """Bind before tilelang factory closures are created during model setup."""
    from hcu_adapter.kernels import index_ops_emu as index_ops

    names = ('load_kv_index', 'candidate_compact_lens',
             'restore_candidate_indices', 'convert_kv_index')
    for name in names:
        bind(index_ops, name, getattr(ops, name))
    return list(names)
