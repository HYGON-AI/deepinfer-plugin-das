"""DeepInfer model and layer policies for HCU."""


def register():
    """Register the configured worker hook before importing the DeepInfer engine."""
    from .bootstrap import register_worker_hook

    register_worker_hook()
