#!/usr/bin/env python3
"""Sweep every embench-iot benchmark once, in order, for the CFU design agent.

A thin preset over the shared experiment infrastructure in
``agents/experiments/harness/`` (sbt lock shim, infra retries, collection,
failure classification, aggregation -- all flags accepted unchanged).  What
differs from the pass@k matrix (``run_matrix.py``) and the ablation ladder
(``run_ablation.py``):

* ``--preset full`` (default) discovers every embench-iot benchmark in suite
  order. ``--preset mini`` selects the five representatives documented in
  ``docs/embench_presets.md``. Use ``--benchmarks`` instead for a custom list.
* Each benchmark runs exactly ONCE per model (``--repeats`` defaults to 1).
* Runs execute strictly in that order (no scheduling shuffle).  Strict order
  needs ``--jobs 1`` (the default); a larger ``--jobs`` overlaps runs.
* ``--models`` defaults to a single config (``deepseek-pro``); pass a comma
  list to sweep the suite once per model.
* ``--raw`` turns the preset into cache maintenance: it rebuilds the
  Embench reference/profile measurement cache for every benchmark and stops,
  without launching the agent or spending a model call. The measurement is
  keyed on the repository content, so a commit invalidates every entry; run
  ``--raw`` once after checking out a new hash, then sweep as usual and every
  run starts from a cache hit instead of paying 2 builds + 2 simulations.
  ``--raw`` ignores ``--models``/``--repeats``/``--layers`` and writes no
  experiment records; ``--profile-cache`` is forced to ``refresh``.
* ``--hw-langs`` schedules the AgentCfu hardware language as a dimension
  (``spinal,verilog,amaranth``): one cell and one run-name token (``hw-<lang>``)
  per language, ``--hw-lang`` rendered by the harness and rejected after ``--``;
  omitting it keeps canonical single-language run names.
* Everything after a bare ``--`` is forwarded verbatim to
  ``agents/run_cfu_agent.py``, so that CLI's original parameters apply to
  every run (e.g. ``--skip-sim``, ``--skip-yosys``, ``--task``,
  ``--no-conformance``).  Flags the harness owns (``--embench``/
  ``--llm-config``/``--run-id``/``--max-iters``/``--visibility``/
  ``--profile-cache``/``--hw-lang``/``--workdir``/``--out-dir``) are rejected
  there, and in ``--raw`` mode the pass-through must keep the measured builds,
  so ``--skip-sim`` is refused too.  Express the owned ones through
  ``--models``/``--max-iters``/``--visibility``/``--profile-cache``/
  ``--hw-langs``.
  Ablation switches passed here are folded into each run's recorded ablation
  flags; ``--layers`` stays the way to schedule the capability ladder.

Usage (see --help for everything):

    # one full run per suite benchmark, in order:
    python3 agents/experiments/run_sweep.py --exp-id sweep-20260213

    # subset / explicit order / agent parameters passed through:
    python3 agents/experiments/run_sweep.py --exp-id sweep-quick \\
        --benchmarks crc32,matmult-int -- --skip-sim --skip-yosys

    # no-conformance mode for every run (keep ISA contract + LLVM IR):
    python3 agents/experiments/run_sweep.py --exp-id sweep-noconf -- --no-conformance

    # after a git hash change: rebuild every benchmark's profile cache first
    # (no model call, no experiment records), then sweep as usual:
    python3 agents/experiments/run_sweep.py --exp-id sweep-full --raw
    python3 agents/experiments/run_sweep.py --exp-id sweep-full --models deepseek41-flash

    # a cheaper subset while iterating on the harness itself:
    python3 agents/experiments/run_sweep.py --exp-id sweep-full --raw \
        --benchmarks aha-mont64,crc32
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agents.experiments.harness import cli, presets


# Preserve the original discovery helper for callers of this script.
all_embench_benchmarks = presets.all_embench_benchmarks


def main(argv: list[str] | None = None) -> int:
    return cli.main(
        argv,
        default_layers="full",
        description=__doc__,
        default_models=("deepseek-pro",),
        default_benchmarks="full",
        default_repeats=1,
        ordered=True,
        supports_raw=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
