# CFU checks and reference solver

Use the standalone checks when you need CFU evidence without running a model. The original solver is optional: its workflow, prompts and provider API are not requirements for new tasks. The [OpenCode pilot](../benchmark_docs/pilot.md) uses the existing validation stages separately from the solver graph. The broader [agent interface](../benchmark_docs/04-agents.md) remains a proposal.

## Standalone imports

Import the modules you need from the repository root. Importing the package does not load LangGraph or the full prompt library. See the [offline example](../README.md#one-minute-offline-check).

| Purpose | Module | Scope |
| --- | --- | --- |
| Check `complete` and `draft` declarations | [declaration.py](cfu_design_agent/runtime/declaration.py) | Standard library only. A consistent declaration does not certify the submitted files. |
| Parse execution status | [cfu_execution.py](cfu_design_agent/benchmark/cfu_execution.py) | Standard library only. Checks records, protocol and flags, not their authenticity. |
| Prepare workloads and check integrity | [embench.py](cfu_design_agent/benchmark/embench.py) · [embench_integrity.py](cfu_design_agent/benchmark/embench_integrity.py) | Requires PyYAML. Uses the existing project layout and measurement protocol. |
| Check hardware and bind evidence | [Hardware checks](cfu_design_agent/runtime/hardware_integrity.py) · [RTL snapshots](cfu_design_agent/runtime/rtl_snapshot.py) · [Provenance](cfu_design_agent/runtime/provenance.py) | Importable without the solver. Validation still needs matching workspace files, configuration and evidence. |

Read the measurement parameters without starting a simulation:

```bash
python3 -c 'from agents.cfu_design_agent.benchmark import embench; print(embench.measurement_parameters())'
```

## Reproducing the reference solver

The [fixed graph](cfu_design_agent/legacy/graph.py) and [prompt library](cfu_design_agent/legacy/prompts.py) belong to the legacy solver. It still uses `flow/`, `stages/`, `state/` and parts of `runtime/`. Original module imports, `build_graph` and `run_agent` are compatible and load the solver dependencies on demand. `submit_stage` and the [delivery audit](cfu_design_agent/stages/implement/submission.py) do not determine the final score.

If the original `mico_env` is configured, inspect the CLI or run offline contract tests:

```bash
conda run -n mico_env python3 agents/run_cfu_agent.py --help
conda run -n mico_env python3 -m unittest agents.tests.test_module_layout agents.tests.test_stage_executor
```

Read the [solver manual](LEGACY.md) and [access policy](specs/agent_access_policy.yaml) before launching a run. The CLI can apply patches and execute commands by default. Even `--dry-run` writes records under `agents/generated/runs/<run_id>/`. Edit only run-scoped design copies, not tracked templates or platform sources. Do not use this CLI as an isolation boundary for untrusted submissions.
