"""Physics-domain-randomization and initial-world archive tools."""

from importlib import import_module

__all__ = [
    "HypothesisReplayVisualizer",
    "PhysicsFeedbackEmitter",
    "PhysicsFeedbackManager",
    "QD_Sampling",
]


def __getattr__(name):
    # CPU-only compression imports must not initialize the simulation stack.
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    for exported in __all__:
        globals()[exported] = getattr(import_module(f".{exported}", __name__), exported)
    return globals()[name]
