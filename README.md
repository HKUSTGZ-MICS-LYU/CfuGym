# CfuGym-Bench

CfuGym-Bench evaluates coding agents on hardware/software co-design. A task gives an agent a fixed RISC-V SoC platform and an Embench workload; the agent implements a custom function unit (CFU) and the C code that uses it. Official grading checks correctness, cycle speedup, and synthesized hardware cost.

## How it works

1. **Task**: pick one of 19 Embench workloads (Mini-5: `nettle-sha256`, `tarfind`, `wikisort`, `xgboost`, `picojpeg`). The agent may edit only the CFU design, intrinsics header, and workload C files.
2. **Solve**: OpenCode runs in an isolated solver image with a read-only platform snapshot. It can iterate with public `selftest` and `bench check`, then seals its answer with `bench submit`.
3. **Grade**: the host replays the sealed submission in a fresh read-only Zone B container. It rebuilds the reference and candidate, runs the hidden verifier and RTL simulation, and estimates CFU cells with Yosys.
4. **Result**: a task passes when verification succeeds, speedup is at least 1.05x, and cell count is at most 100,000. The leaderboard publishes reviewed, sanitized summaries.

Closed-track runs use `--network none`; the model API is reached through a host-side proxy over a Unix socket, and Web Search/WebFetch are disabled. `--allow-network` is for explicit open-track experiments only.

## Quick start

Requirements: Python 3.10+ with PyYAML, Docker, an `opencode` binary, and the Embench/SW submodules. If Docker reports a permission error, prefix commands with `sg docker -c '...'`.

```bash
# List tasks and presets
python3 -m cfubench list
python3 -m cfubench list --preset mini

# Run, seal and grade one task (set the API key expected by the config)
export HKUSTGZ_API_KEY=...
python3 -m cfubench run-and-grade \
  --task crc32 --hw-lang spinal \
  --image cfubench/solver:p2 \
  --llm-config deepseek-flash-1017 \
  --opencode-bin opencode

# Run the whole Mini-5 preset in parallel
python3 -m cfubench benchmark --preset mini \
  --llm-config deepseek-flash-1017 \
  --opencode-bin opencode --jobs 2

# Optional: verify the reference implementation without an LLM
python3 -m cfubench check-baseline --preset mini --hw-lang verilog \
  --image cfubench/solver:p2
```

Defaults: `--timeout 3600`, `--grade-timeout 1800`, `--max-llm-calls 500`, `--max-total-tokens 20000000`, `--image cfubench/solver:p2`, `--preset mini`. Pass `0` for unlimited calls/tokens.

Manual flow:

```bash
python3 -m cfubench prepare --task crc32 --hw-lang verilog --cost-backend yosys
# edit the workspace, then:
python3 -m cfubench submit <run-id>
python3 -m cfubench grade <run-id> --image cfubench/solver:p2
```

Inside a solver workspace, the common commands are:

```bash
bench check
bench submit
selftest --task crc32 --hw-lang spinal --frequency-mhz 100 --mode full
selftest --task crc32 --hw-lang spinal --frequency-mhz 100 --mode unit \
  --test /scratch/dev_tests/test.c
```

`selftest` supports `--mode sw` (fast compile/link), `unit` (agent-authored scalar/CFU tests under `/scratch/dev_tests`), `hw` (optional `--with-yosys` cell estimate), and `full` (public Embench smoke test). All are public checks, not official grading.

## Outputs

- Single run: `agents/generated/cfubench/<run-id>/` (`recipe.json`, `agent.json`, `llm_usage.json`, report JSON).
- Batch: `agents/generated/cfubench/<batch-id>-batch/summary.json` and per-task runs/logs.
- Leaderboard: reviewed summaries live in [`leaderboard/results.json`](leaderboard/results.json); build and preview with [`leaderboard/README.md`](leaderboard/README.md).

## Further reading

- [Pilot guide](benchmark_docs/pilot.md) — task details, sandbox, grading and options.
- [Leaderboard](leaderboard/README.md) — adding results and publishing.
- [Design overview](benchmark_docs/README.md) — benchmark contracts and architecture.
- [CFU design guide](skills/cfu-designer/SKILL.md) — hardware methodology and templates.
- [Legacy solver and experiments](agents/LEGACY.md) — reference solver and ablation tooling.
- [Contributor guidance](AGENTS.md) · [License](LICENSE)
