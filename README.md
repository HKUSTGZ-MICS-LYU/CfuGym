# CfuGym-Bench

CfuGym-Bench evaluates how coding agents work across software and hardware. Its first task family is **RISC-V custom function unit (CFU) optimization**: given a C workload and a fixed processor platform, implement an accelerator and the software that calls it. Does it produce the right result? How many cycles does it save? What hardware does it cost?

**Status: local pilot.** [Run OpenCode on Embench](benchmark_docs/pilot.md) or prepare a task for manual editing. The pilot covers 19 co-design tasks (including the original CfuGym Mini-5 preset), SpinalHDL, Verilog and Amaranth, and the Yosys and Vivado cost paths. It isolates the solver with Linux Bubblewrap or the immutable solver image. Grading still executes reviewed code on a trusted local worker or a Zone B container; this is not a public submission service.

```bash
python3 -m cfubench list
python3 -m cfubench list --preset mini
python3 -m cfubench prepare --task crc32 --hw-lang verilog --cost-backend yosys
```

These commands require PyYAML, the pinned Embench checkout and `sw/embench`, but no model or EDA tools. The [pilot guide](benchmark_docs/pilot.md) covers dependencies, network access, submission and replay.

OpenCode can use the original-style `agents/llm_configs/*.json` schema with an `api_key` or `api_key_env`: pass `--llm-config NAME` and let the [host-side proxy](benchmark_docs/pilot.md#original-style-api-key-config-host-proxy) hold the upstream secret.

## Run a whole benchmark preset

Run every task in the original CfuGym Mini-5 preset with up to four concurrent
solver/grade jobs in one command:

```bash
python3 -m cfubench benchmark --preset mini --agent opencode \
  --llm-config deepseek-flash --allow-network --jobs 4
```

The command generates unique batch/run IDs, launches isolated `run-and-grade`
children, shows live per-job OpenCode/grading status with tqdm on stderr, and
prints the aggregate summary JSON to stdout. The full summary and logs are
written under `agents/generated/cfubench/<batch-id>-batch/`. Defaults are
`--preset mini`, `--image cfubench/solver:p2`, `--jobs 1` and `--repeats 1`;
use `--preset full` for all 19 tasks, `--tasks a,b` for an explicit subset, and
`--repeats N` for R>1. `--max-llm-calls` and `--max-total-tokens` are
**per-job** limits (`0` means unlimited). Each job is cleaned of `scratch/` and
`home/` after completion unless `--keep-scratch` is passed; Vivado PPA evidence
is retained. `--jobs 4` needs enough Docker memory/CPU for four containers
(each defaults to 12 GiB and 8 CPUs; override with `CFUBENCH_DOCKER_MEMORY` /
`CFUBENCH_DOCKER_CPUS`).

Before a scored batch, validate the reference baseline without spending LLM
tokens:

```bash
python3 -m cfubench check-baseline --preset mini --hw-lang verilog \
  --image cfubench/solver:p2
```

It runs only the isolated reference software build and scalar simulation for
each selected task and exits nonzero unless every task reaches
`EMBENCH_VERIFY_PASS` with positive cycles. Failure logs are retained under
`agents/generated/cfubench/<batch>-baseline/logs/`.

## Run one benchmark (R=1)

R=1 means one task, one solver run and one independent grade. Pick a task from `python3 -m cfubench list`, or take one of the five Mini-5 tasks from:

```bash
python3 -m cfubench list --preset mini
```

For example, run, seal and grade `crc32` once in a single command:

```bash
python3 -m cfubench run-and-grade \
  --agent opencode --llm-config deepseek-flash --allow-network \
  --image cfubench/solver:p2 --timeout 7200 \
  --grade-timeout 1800 \
  --max-llm-calls 200 --max-total-tokens 5000000 \
  --task crc32 --hw-lang verilog --cost-backend yosys \
  --run-id crc32-r1-001
```

`run-and-grade` requires `--image`; that image is used for both the solver sandbox and the fresh read-only Zone B grading container. To keep the two stages separate, use `python3 -m cfubench run ...` followed by `python3 -m cfubench grade <run-id> --image cfubench/solver:p2` (or `grade --trusted-local` on a reviewed host worker). Without `--image`, `run` uses Bubblewrap and a standalone `opencode`.

`--run-id` is the experiment identifier; use a fresh ID for every repeat. `--hw-lang` and `--cost-backend` default to `spinal` and `yosys`. `--max-llm-calls` and `--max-total-tokens` are optional proxy limits (`0` means unlimited). For a different single task, only change `--task` and `--run-id`; to run the full Mini-5 batch in parallel use `cfubench benchmark --preset mini ...` above. `--image` requires access to the Docker daemon; if `/var/run/docker.sock` reports permission denied, use a user in the `docker` group or prefix the command with `sg docker -c '...'`.

Add `--plan-first` to `run`, `run-and-grade`, `benchmark` or `repair` to run one OpenCode
Plan-agent round before the Build-agent implementation. Both phases share the same
OpenCode session, workspace, proxy budget and overall timeout; the plan phase is capped
at 600 seconds, runs with a read-only workspace and no `bench submit` socket, and is
instructed to return a plan only.

## Start here

| Goal | Read |
| --- | --- |
| Preview or publish the single-submit leaderboard | [Leaderboard and GitHub Pages](leaderboard/README.md) |
| Explore a real workload | [19 Embench tasks](benchmark_docs/pilot.md#task-set) · [Additional custom workloads outside the pilot](benchmarks/custom/README.md) |
| Run an optimization loop | [Opt-in repair/optimize track](benchmark_docs/09-repair-track.md) |
| Reuse checks without starting a model | [CFU modules](agents/README.md) |
| Understand the proposed benchmark | [Design overview](benchmark_docs/README.md) · [Worked submission](benchmark_docs/02-contracts.md) · [CFU scoring](benchmark_docs/05-cfu.md) |
| Reproduce earlier experiments | [Reference solver](agents/LEGACY.md) · [Experiment matrix](docs/agent_pass_at_k_experiment_matrix.md) |
| Find an old script or research note | [Shell presets](scripts/README.md) · [Documentation index](docs/README.md) |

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

Inspect `git submodule status` before initializing hardware dependencies. Check each submodule for local changes first. Hardware builds require a JDK, sbt, SpinalHDL and the appropriate RISC-V toolchain. See the [validation guide](skills/cfu-designer/references/validation-flow.md), [CFU design templates](skills/cfu-designer/SKILL.md) and [documentation index](docs/README.md).

[Contributor guidance](AGENTS.md) · [Upstream VexiiRiscv documentation](https://spinalhdl.github.io/VexiiRiscv-RTD/master/VexiiRiscv/Introduction/) · [License](LICENSE)
