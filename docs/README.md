# Reference documentation

Start with the [project overview](../README.md) for current capabilities or the [benchmark design](../benchmark_docs/README.md) for the proposed system. English is the primary language for maintained documentation. Archived notes retain their original language and may describe older revisions, machines, or unpublished experiments.

## Prompt contract

- [Prompt writing rules](PROMPT.md) — task instructions, runtime phases, repair feedback and approval policy

## Reproducing the reference solver

- [Solver manual](../agents/LEGACY.md) and [hardware/software walkthrough](cfu_agent_sw_hw_coding_system.md)
- [Experiment matrix and ablations](agent_pass_at_k_experiment_matrix.md) and [failure taxonomy](cfu_agent_failure_taxonomy.md)
- [Vivado PPA and parallel validation](cfu_agent_vivado_ppa.md)
- [Original solver design](agent_v2_plan.md) — design context, not a requirement for other agents

## Hardware and historical experiments

Project-specific hardware tools were retired with the historical tree; see [recovery instructions](#recovering-retired-material) and the [preset inventory](../scripts/README.md) for shell commands. The [archive](archive/README.md) keeps technical material worth reproducing. The separate `doc/litex/` tree contains upstream system build inputs, not just prose; it is outside this documentation cleanup.

## Recovering retired material

The last complete pre-cleanup tree is `2750038f8371575af0589651ac3871602f806c09`. From a checkout with that Git history, inspect a file without changing your worktree, or export the old assets into a fresh temporary directory:

```bash
git show 2750038f:docs/benchmark_profile_fairness_plan.md
archive=$(mktemp -d) && git archive 2750038f -- tools docs run_docker.sh | tar -xf - -C "$archive"
```

This export is historical source, not a runnable environment. It includes the retired tool tree and the privileged desktop launcher. Do not run either against a working checkout by default.

| Retired proposal under `docs/` | Use instead |
| --- | --- |
| `cfugym_opensource_and_research_roadmap.md` | [Milestones and exit criteria](../benchmark_docs/06-migration.md) |
| `overall_revision_on_agent_flow.md`, `cfu_agent_stage_executor_migration.md` | [Reference implementation](../agents/LEGACY.md) and [new agent boundary](../benchmark_docs/04-agents.md) |
| `cfu_agent_workload_llvm_ir_plan.md` | [Implemented IR exporter](../agents/cfu_design_agent/ir/) and [solver manual](../agents/LEGACY.md#code-layout) |
| `benchmark_profile_fairness_plan.md` | [Measurement protocol](../benchmark_docs/05-cfu.md) and [archived semantic checks](archive/embench_semantic_validation_plan.md) |
