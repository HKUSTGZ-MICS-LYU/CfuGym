# CfuGym-Bench

CfuGym-Bench evaluates how coding agents work across software and hardware. Its first task family is **RISC-V custom function unit (CFU) optimization**: given a C workload and a fixed processor platform, implement an accelerator and the software that calls it. Does it produce the right result? How many cycles does it save? What hardware does it cost?

**Status: migration in progress.** This repository contains the VexiiRiscv/MiCo platform, workloads, standalone CFU checks and an optional LangGraph reference solver. The agent-independent sandbox, submission service and replay CLI are [planned](benchmark_docs/06-migration.md), not installed. The reference solver's tool permissions do not isolate an arbitrary shell.

## Start here

| Goal | Read |
| --- | --- |
| Explore a real workload | [Six custom workloads](benchmarks/custom/README.md) · [Hamming distance search](benchmarks/custom/src/popcount-hamming/popcount_hamming.c) |
| Reuse checks without starting a model | [CFU modules](agents/README.md) |
| Understand the proposed benchmark | [Design overview](benchmark_docs/README.md) · [Worked submission](benchmark_docs/02-contracts.md) · [CFU scoring](benchmark_docs/05-cfu.md) |
| Reproduce earlier experiments | [Reference solver](agents/LEGACY.md) · [Experiment matrix](docs/agent_pass_at_k_experiment_matrix.md) |
| Find an old script or research note | [Shell presets](scripts/README.md) · [Hardware tools](tools/README.md) · [Documentation index](docs/README.md) |

## One-minute offline check

Run from the repository root with Python 3.10 or newer. No model, third-party packages, submodules or hardware tools are needed. This example checks a draft declaration and parses a synthetic status record; it does not execute a candidate.

```bash
python3 -S - <<'PY'
from agents.cfu_design_agent.runtime import declaration
from agents.cfu_design_agent.benchmark import cfu_execution

error = declaration.implementation_submit_error({"design_type": "draft"})
print(error)
record = cfu_execution.parse_status(
    "EMBENCH_CFU_STATUS benchmark=demo flags=0 protocol=sticky_csr_801_v1"
)
print(record["benchmark"], record["ok"])
PY
```

Expected output:

```text
draft requires a nonempty unimplemented list naming missing behavior
demo True
```

`True` describes the status record, not a passing solution.

## Reading a CFU result

- **Correctness:** check workload verification, observable outputs and applicable execution status against the scalar reference. Compilation and agent-authored tests alone do not establish correctness.
- **Performance:** compare uninstrumented `reference` and `cfu` simulation cycles. Use `profile` only to locate hotspots. Do not pool current Embench `cold_single_invocation_v2` measurements with earlier protocols.
- **Cost:** report the target, tool and scope (CFU or full SoC). Yosys estimates are not Vivado implementation results. A measurement belongs to the design and build artifacts that produced it.

## Hardware development

Inspect `git submodule status` before initializing hardware dependencies. Check each submodule for local changes first. Hardware builds require a JDK, sbt, SpinalHDL and the appropriate RISC-V toolchain. See the [validation guide](skills/cfu-designer/references/validation-flow.md), [MiCo integration](README_MICO.md), [BNRV SoC](README_BNRV_SoC.md) and [CFU design templates](skills/cfu-designer/SKILL.md).

[Contributor guidance](AGENTS.md) · [Upstream VexiiRiscv documentation](https://spinalhdl.github.io/VexiiRiscv-RTD/master/VexiiRiscv/Introduction/) · [License](LICENSE)
