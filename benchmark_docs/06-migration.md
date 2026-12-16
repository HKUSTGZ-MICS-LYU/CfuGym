# 06 · Migration, cleanup and release gates

[Overview](README.md) · [Architecture](01-architecture.md) · [Negative tests](03-sandbox.md#negative-tests-required-before-release)

## Implementation order

Keep the legacy CLI operational while the new one is built. P0 has started. The [local pilot](pilot.md) implements a narrow path through P1–P4: public workspaces, OpenCode with a host-side API-key proxy, file receipts, isolated simulator JVMs, a separate Vivado slot pool and local CFU replay. It does not complete these phases. The platform team can work on P1–P3 while hardware maintainers prepare P4 controls after the format is locked. P5 requires both P2 and P4.

| Phase | Deliverables | Acceptance and fallback |
| --- | --- | --- |
| P0 · Inventory | Record repository and submodule revisions, dependencies, licensing, entry points and protected assets. Separate current documentation from old experiments. | Preserve hardware, measurement rules, user configuration, original results and reproducibility. See the inventory below. |
| P1 · Contracts | Independent Python package, `validate/import/report`, versioned schemas, content store, sample plans and [test vectors](02-contracts.md). | No LLM, LangGraph or sbt required. Handle duplicates, blank rows, missing submissions, scope violations and bad digests deterministically. Never execute imported code on the host. |
| P2 · First verdict | Isolated worker, `grade/replay`, external integer comparator, accounting, cleanup and signatures. | Positive control passes, wrong answer fails, forged logs have no effect. Two cold replays agree. Stop intake on isolation failure; no bare-host fallback. |
| P3 · Agents | `run`, `exec`, public `check`, exit-based collection and explicit `submit`. Pilot Harbor and pin two CLI recipes. | Script edits and offline patches produce the same digest. Two independent clients require no grader changes. Unsupported network or sealing policies mean external-only submissions. |
| P4 · CFU replay | Pin the hardware image, one original workload, a known candidate and negative controls. Wrap preparation, build, simulation and cost inside the suite with an isolated legacy state adapter. | Compare correctness, failure reasons, raw cycles, speed floor and cost basis. Explain every discrepancy. If no old positive control exists, create a human baseline, never invent history. |
| P5 · Hidden cases | [New ABI](05-cfu.md), generator, external observation, independent controls, meaningful execution checks and a second substantial task. | Reject fixed answers, public-only solutions, timing tampering, false output, no-op designs and mismatched RTL. No positive control means no leaderboard. |
| P6 · Default switch | Release lock, quickstart, integration and authoring guides, compatibility matrix. Core-only install by default; EDA, Harbor and the old solver are optional. | Run a general task without hardware submodules. Validate the hardware image independently. Keep compatibility paths until users can migrate; never rewrite historical scores. |

First target: turn the sample files, expected digests and rejected answers into fixtures, then close the P2 loop. Avoid splitting repositories, rewriting agents or starting commercial synthesis at the same time. Estimate runner concurrency and storage only after measurement. Limit hardware concurrency by CPU, memory, disk and license slots, not model concurrency alone.

## Cleanup inventory

The original inventory used `9e7ed47b`. The last complete tree before the English documentation and tool cleanup is `2750038f`. See [recovery instructions](../docs/README.md#recovering-retired-material). A missing internal caller does not rule out an external user.

| Scope | Decision and evidence |
| --- | --- |
| Completed: generated files and duplicate guides | Removed the tracked CPython 3.10 cache, not the [Yosys source](../skills/cfu-designer/scripts/yosys_cost_report.py). Retired duplicate MiCo/BNRV guides and corrected v2 measurement documentation in the [solver manual](../agents/LEGACY.md) and [workload guide](../benchmarks/custom/README.md). |
| Completed: solver boundary | [Fixed workflow and prompts](../agents/cfu_design_agent/legacy/) load on demand. [Declaration checks](../agents/cfu_design_agent/runtime/declaration.py) run independently. Old CLI and import paths remain. Replaced upstream LangGraph snapshots with official links. This is not yet independent CFU grading. |
| Completed: documentation | English is the primary language for maintained material. Preserve original-language research notes in the [archive](../docs/archive/README.md). Five superseded proposals have a [replacement map](../docs/README.md#recovering-retired-material). |
| Completed: launchers | Retired the hardcoded `exp.sh` with its [recipe](../agents/LEGACY.md#retired-experiment-shortcut) preserved. Removed the privileged desktop launcher. Moved six unique generation and simulation presets without changing arguments. Four documented root entry points remain. See the [shell inventory](../scripts/README.md). |
| Completed: historical utilities | Retired project-specific hardware drivers after the English docs pass. See the [recovery instructions](../docs/README.md#recovering-retired-material) for the historical tree; do not include those drivers in the future core package. |
| Pending: experiment launchers | Matrix, ablation, sweep and the ISA/conformance script share infrastructure but differ in defaults and historical behavior. Migrate scheduling once. Retire duplicate entry points only after read-only aggregation, argument mapping and one deprecation cycle. |
| Pending: reporting | [Collection](../agents/experiments/harness/collection.py) has v1-specific notices; [reporting](../agents/experiments/harness/reporting.py) still contains v1 wording. Add separate legacy/v1/v2/unknown fixtures rather than rewriting archived data. |
| Preserve: reference solver | Keep `flow`, `state`, `stages`, `ir`, transport and memory out of the future core installation. [Dispatch](../agents/cfu_design_agent/stages/implement/__init__.py) still uses separate hardware/software delivery and gate mode. Preserve public imports, mock targets and checkpoint readers. |
| Preserve: platform and build assets | `src/`, `project/`, `build.sbt`, `skills/cfu-designer/` and `benchmarks/custom/` have path-sensitive inputs, including tracked Verilog templates. Keep Docker build helpers, LiteX, CI and Mill until their build and publication roles have verified replacements. |
| Preserve: submodules and results | Lock all seven gitlinks under `sw`, `ext` and `benchmarks` as applicable. Do not require recursive checkout for the future core. Do not publish or bulk-delete generated runs, local configuration, simulation or synthesis data. Any future retention policy must check ownership and evidence references. |

## Review checklist

1. Record dirty files and submodule state. Check CLI users, dynamic imports, shell paths, mock targets, access policies, cache keys, build rules, documentation and CI. Name a replacement, maintainer, last compatible revision and rollback path for each retirement.
2. Prefer excluding an asset from distribution before moving it. Preserve historical records read-only or explicitly mark imports. Review behavioral changes, moves and deletion separately so rollback is local.
3. Run focused offline tests for imports, submissions, integrity, visibility and verdicts. Check fixed artifact locations before running full Python discovery. Never contact a live model in automated tests. Hardware changes additionally require matched builds, scalar and candidate simulation and relevant cost checks. Syntax or argument checks are not hardware validation.

## Definition of done

- Import, grade and replay a software task without `sw`, EDA, LangGraph or model credentials. Add another domain by changing only its suite and release lock.
- Use the same collector and grader for two coding agents and an offline submission. Prompt changes require no core changes. Keep samples, retries and hidden feedback separate.
- Explain every CFU replay difference. Validate new tasks with positive and negative controls, check public bundles for private markers and explicitly downgrade weak evidence.
- Trace every published result to its release lock, sample, receipt, verdict and replay record. Report incomplete coverage and permissions. Never rank across incompatible protocols or trust levels.
