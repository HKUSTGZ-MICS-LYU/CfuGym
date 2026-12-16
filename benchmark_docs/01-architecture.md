# 01 · Architecture and upstream choices

[Overview](README.md) · [Worked contract](02-contracts.md) · [Implementation order](06-migration.md)

## What to reuse

These observations come from upstream documentation and source, not local runs of the upstream images. Pin commits, image digests and licensing terms before integration. A link to `main` is not an experiment revision.

| Reference | How it works | Decision for CfuGym-Bench |
| --- | --- | --- |
| SWE-bench [evaluation guide](https://github.com/SWE-bench/SWE-bench/blob/main/docs/guides/evaluation.md) and [grading](https://github.com/SWE-bench/SWE-bench/blob/main/swebench/harness/grading.py) | A prediction can consist of `instance_id`, `model_name_or_path` and `model_patch`. Full resolution requires fixing failing tests and preserving passing tests. Reusing a run ID can reuse an earlier result. | Accept offline predictions and test for regressions. Identify submissions by content, not run ID. Support file submissions as well as patches. |
| [HWE-Bench](https://github.com/pku-liang/hwe-bench) · [agent recipes](https://github.com/pku-liang/hwe-bench/blob/main/docs/agents.md) · [collection bridge](https://github.com/pku-liang/hwe-bench/blob/main/hwe_bench/harness/harbor/verify_bridge.py) | Per-PR environments become Harbor tasks. A bridge extracts patches and rejects duplicate instance IDs. Only nonempty patches enter the prediction file. An offline evaluator, not Harbor's placeholder reward, scores them. | Separate solving from grading. Preallocate all sample IDs so missing answers stay in the denominator. Reuse heavy toolchain layers across tasks on the same hardware platform. |
| Harbor [task format](https://docs.harborframework.com/tasks/overview) and Terminal-Bench [separate verifier guide](https://github.com/harbor-framework/terminal-bench/blob/main/docs/SEPARATE_VERIFIER_CONVERSION.md) | `instruction.md` is separate from the environment and tests. In separate mode, top-level `artifacts` transfer declared files to a fresh verifier with its own dependencies. | Reuse agent integrations and task execution where possible. Transfer only authorized artifacts. A fresh container still runs untrusted code: do not accept a candidate-written reward. |

## A small grader with interchangeable runners

Start with a file-based offline importer and a local OCI execution backend. Try Harbor first for live coding agents. Runners handle client installation, sessions and scheduling. CfuGym-Bench owns task identity, submission rules, isolation checks, replay, results and hardware evidence. Both input routes must use one grader.

| Proposed component | Owns | Must not depend on |
| --- | --- | --- |
| `cfubench/contracts/` | Task, batch, receipt and result schemas; canonical encoding | LangGraph, LLM clients, EDA, container services |
| `cfubench/controller/` | Sample allocation, budgets, sealing, grading dispatch, reports | Agent stages, `sim.yaml`, CFU state fields |
| `cfubench/backends/` | Worker lifecycle, resource accounting, read-only snapshot export | Prompts and scoring formulas |
| `integrations/` | Predictions, CLI execution, Harbor, legacy exports | Private cases, signing keys, authority to change a score |
| `suites/<suite>/` | Public workspace builder, I/O contract, reviewed scoring rules and controls | Agent vendor or scheduler |
| Private store outside the repository | Hidden data, reference outputs, judge images and release manifests | Solver-visible mounts |

Only register reviewed, versioned rules. Third-party tasks may select approved execution profiles and comparators, not import arbitrary modules into the controller or supply host shell commands. Prefer existing argument/output or file comparators before adding a new scoring plugin.

### Harbor acceptance test

Export the smoke task, public environment and allowed paths. Bind each trial to a planned sample. Independently collect the frozen files and pass them to the offline grader. Compare empty and nonempty submissions, timeouts, duplicate trials, network restrictions and candidate digests with the local backend. If only an agent-written diff is available or freeze order or network policy cannot be verified, classify the input as `external`. Do not certify the online budget.

## What happens to existing code

| Current modules | Responsibility after migration |
| --- | --- |
| [Flow wiring](../agents/cfu_design_agent/flow/wiring.py), [implementation dispatch](../agents/cfu_design_agent/stages/implement/__init__.py) | Profiling, analysis, ISA planning, implementation and repair are solver choices. Tool and no-tool paths still have callers. |
| [Declaration check](../agents/cfu_design_agent/runtime/declaration.py), [stage submission](../agents/cfu_design_agent/runtime/stage_executor.py), [delivery transaction](../agents/cfu_design_agent/stages/implement/delivery.py) | Keep independent validation and atomic edits. Do not require `submit_stage`, a diagnosis grammar or per-stage retries. |
| [Access policy](../agents/specs/agent_access_policy.yaml), [source masking](../agents/cfu_design_agent/runtime/source_visibility.py) | Keep these for the reference solver. External shells bypass them. Construct a public workspace and verify the submitted file set independently. |
| [Embench](../agents/cfu_design_agent/benchmark/embench.py), [integrity](../agents/cfu_design_agent/benchmark/embench_integrity.py), [simulation verdict](../agents/cfu_design_agent/stages/verify/software.py) | Compare fixed candidates before extracting a CFU grader. The controller should not run the entire solver graph. |
| [RTL snapshots](../agents/cfu_design_agent/runtime/rtl_snapshot.py), [provenance](../agents/cfu_design_agent/runtime/provenance.py) | Make evidence binding universal. Keep ROM, ELF and synthesis matching in the CFU suite. |
| [Statistics](../agents/experiments/harness/metrics.py), [historical collection](../agents/experiments/harness/collection.py) | Distinguish sampling from repair budgets. Preserve old records read-only; never infer new scores from legacy `complete` status or logs. |

The test of generality is whether a second non-hardware suite can run without controller changes, and whether another agent can join without grader changes. A new graph API or MCP server is not a prerequisite.
