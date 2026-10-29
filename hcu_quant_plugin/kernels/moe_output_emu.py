def merge(shared, routed, scale):
    if shared is None:
        return routed.mul_(scale)
    return shared.add_(routed, alpha=scale)
