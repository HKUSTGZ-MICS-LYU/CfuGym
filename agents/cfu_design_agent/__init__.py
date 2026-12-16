"""CFU utilities. Only explicit solver entry points load the legacy agent."""

__all__ = ["build_graph", "run_agent"]


def __getattr__(name: str):
    if name in __all__:
        from .legacy import graph

        return getattr(graph, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
