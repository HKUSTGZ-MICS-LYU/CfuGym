"""Zero-invasion evaluation harness for external coding agents (Codex / Claude Code)."""

from __future__ import annotations

__all__ = ["ExternalAgentConfig", "run_external_agent"]


def __getattr__(name: str):
    if name in ("ExternalAgentConfig", "run_external_agent"):
        from . import cli

        return getattr(cli, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
