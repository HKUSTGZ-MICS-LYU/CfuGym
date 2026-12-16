# Reference solver experiments

This guide describes the original CFU solver, **not** the future benchmark leaderboard. The [original design notes (Chinese)](archive/agent_pass_at_k_experiment_matrix.md) retain the detailed matrix, ablation rationale and historical metadata.

## Choose a run type

| Entry point | Purpose |
| --- | --- |
| [Matrix](../agents/experiments/run_matrix.py) | Cross model configurations with workloads and independent repeats. |
| [Sweep](../agents/experiments/run_sweep.py) | Use the existing sweep preset for the reference solver. |
| [Ablation](../agents/experiments/run_ablation.py) | Select the cumulative capability ladder below. |

Use a new experiment ID, locally available model configurations and the same workload revisions, budgets and toolchain for all compared cells. Inspect `--help` first. Planning with `--dry-run` still writes metadata. Place harness flags before the `--` separator and agent options after it. Removing `--dry-run` can invoke paid models and hardware tools.

## Read the numbers

The [legacy metrics implementation](../agents/experiments/harness/metrics.py) distinguishes `pass@k_budget` (completion by verification submission *k* in a single run, averaged across repeats) from `pass@k_sample` (at least one success in *k* independent runs). A repair is not an independent sample. Report sample counts and infrastructure failures. Do not merge speedups across measurement protocols or substitute Yosys cell counts for Vivado resources.

## Layered ablations

The `isa-visibility-devconf-ir-v3` design adds one capability at a time. Adjacent differences are conditional on all earlier layers, not independent main effects.

| Layer | ISA contract | Visibility | Development conformance | LLVM IR |
| --- | --- | --- | --- | --- |
| `l0-none` | off | basic | off | off |
| `l1-isa` | on | basic | off | off |
| `l2-vis` | on | extended | off | off |
| `l3-devconf` | on | extended | dev | off |
| `l4-ir` | on | extended | dev | on |

Do not override visibility or conformance globally for the ladder. `basic` still exposes the workload and required interfaces. Agent-authored development tests and IR are evidence, not official correctness or cycle measurements. The legacy `full` preset is not an alias for `l4-ir`. Keep older experiment schemas in separate batches and read them using the original aggregation path.
