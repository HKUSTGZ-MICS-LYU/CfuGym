"""Embench suites for experiment scheduling, independent of ablation layers."""

from __future__ import annotations

from pathlib import Path


# In sweep order. The values are historical stratum sizes, NOT repeat counts.
# See docs/embench_presets.md for the selection and weighting protocol.
MINI_WEIGHTS = {
    "nettle-sha256": 4,
    "tarfind": 5,
    "wikisort": 3,
    "xgboost": 5,
    "picojpeg": 2,
}


def all_embench_benchmarks(workdir: Path) -> list[str]:
    """Discover the suite in adapter order, without loading agent deps at CLI import."""
    try:
        from agents.cfu_design_agent.benchmark import embench
    except ImportError as exc:
        raise SystemExit(
            f"cannot import the agent's benchmark adapter ({exc}); "
            "run this preset in the agent environment (conda run -n mico_env) "
            "or pass --benchmarks explicitly"
        ) from exc

    names = embench.list_benchmarks(workdir)
    if not names:
        raise SystemExit(
            f"no embench-iot benchmarks found under {workdir / embench.EMBENCH_ROOT / 'src'}; "
            "check --workdir or pass --benchmarks explicitly"
        )
    return names


def resolve(preset: str, workdir: Path) -> list[str]:
    names = all_embench_benchmarks(workdir)
    if preset == "full":
        return names
    if preset != "mini":
        raise ValueError(f"unknown benchmark preset: {preset}")
    missing = MINI_WEIGHTS.keys() - set(names)
    if missing:
        raise SystemExit("--preset mini missing benchmarks: " + ", ".join(sorted(missing)))
    return list(MINI_WEIGHTS)
