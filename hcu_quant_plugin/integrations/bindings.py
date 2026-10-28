def bind(owner, name, implementation):
    from hcu_adapter.ops.registry import replace
    original = getattr(owner, name, None)
    if original is implementation:
        return original
    return replace(owner, name, implementation, namespace="hcu_quant_plugin", expected=original)
