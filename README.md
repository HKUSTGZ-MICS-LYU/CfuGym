# CfuGym-Bench

[![Leaderboard](https://img.shields.io/badge/Leaderboard-Live-2ea44f?style=for-the-badge&logo=githubpages&logoColor=white)](https://hkustgz-mics-lyu.github.io/CfuGym-Bench/leaderboard/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#quick-start)
[![Docker](https://img.shields.io/badge/Docker-Solver%20image-2496ED?logo=docker&logoColor=white)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Local%20pilot-orange)](#quick-start)

**CfuGym-Bench** evaluates coding agents on hardware/software co-design. A task gives an agent a fixed RISC-V SoC platform and an Embench workload; the agent implements a custom function unit (CFU) and the C code that uses it. Official grading checks correctness, cycle speedup, and synthesized hardware cost.

[![Open the leaderboard](https://img.shields.io/badge/Open%20the%20Leaderboard-View%20results-blue?style=flat-square)](https://hkustgz-mics-lyu.github.io/CfuGym-Bench/leaderboard/)

## Leaderboard

The live leaderboard compares reviewed, single-submit results:

**[https://hkustgz-mics-lyu.github.io/CfuGym-Bench/leaderboard/](https://hkustgz-mics-lyu.github.io/CfuGym-Bench/leaderboard/)**

- Reviewed data: [`leaderboard/results.json`](leaderboard/results.json)
- How results are verified and published: [`leaderboard/README.md`](leaderboard/README.md)

> *Disclaimer:* Current benchmarking is conducted with R=1 (a single run per task) without repeated trials. Results, rankings, and token/cost figures are therefore indicative rather than statistically robust, and may change as additional runs are collected.

## How it works

1. **Task** — choose one of 19 Embench workloads (Mini-5: `nettle-sha256`, `tarfind`, `wikisort`, `xgboost`, `picojpeg`). The agent may edit only the CFU design, intrinsics header, and workload C files.
2. **Solve** — OpenCode runs in an isolated solver image with a read-only platform snapshot. It iterates with public `selftest` and `bench check`, then seals its answer with `bench submit`.
3. **Grade** — the host replays the sealed submission in a fresh read-only Zone B container, rebuilding the reference and candidate, running the hidden verifier and RTL simulation, and estimating CFU cells with Yosys.
4. **Result** — a task passes when verification succeeds, speedup is at least 1.05x, and cell count is at most 100,000.

Closed-track runs use `--network none`; the model API is reached through a host-side proxy over a Unix socket, and Web Search/WebFetch are disabled. `--allow-network` is for explicit open-track experiments only.

## LLM configuration

`--llm-config` accepts a name under `agents/llm_configs/` or a JSON path. The API key is read from the environment variable named by `api_key_env` on the host and is never copied into the sandbox. Example `agents/llm_configs/deepseek-flash.json`:

```json
{
  "name": "DeepSeek V4.1 Flash-1217 (DeepSeek)",
  "model": "deepseek-flash",
  "base_url": "https://api.deepseek.com/v1",
  "api_key_env": "DEEPSEEK_API_KEY",
  "api_mode": "auto",
  "thinking": true,
  "reasoning_effort": "high",
  "context_window_tokens": 1048576,
  "output_reserve_tokens": 32768
}
```

```bash
export DEEPSEEK_API_KEY=sk-...
python3 -m cfubench benchmark --preset mini \
  --llm-config deepseek-flash --opencode-bin opencode --jobs 2
```

The variable name is determined by the config's `api_key_env` field (for example `DEEPSEEK_API_KEY`); do not commit real keys. An inline `api_key` field is also supported, but the environment-variable form is preferred.

## Quick start

Requirements: [`uv`](https://docs.astral.sh/uv/), Docker, an `opencode` binary, and the Embench/SW submodules. The host Python runtime environment is pinned in [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock); the pinned RISC-V/EDA toolchain stays inside [`containers/cfubench/Dockerfile`](containers/cfubench/Dockerfile). If Docker reports a permission error, prefix commands with `sg docker -c '...'`.

### Create the runtime environment with uv

Install `uv` if needed (`curl -LsSf https://astral.sh/uv/install.sh | sh`), then from the repository root:

```bash
# Creates .venv from uv.lock using the Python version in .python-version (3.12).
# uv can download that Python automatically when it is missing.
uv sync --locked

# Activate the environment, then run the benchmark normally.
source .venv/bin/activate
python -m cfubench list --preset mini
```

Alternatively, keep using `uv run` without activating:

```bash
uv run --locked python -m cfubench list --preset mini
```

`uv sync --locked --no-dev` skips only the test dependency (`httpx`). Without `uv`, use Python 3.10+ and install the runtime dependencies from `pyproject.toml`. The examples below assume the environment is active.

```bash
# List tasks and presets
python3 -m cfubench list
python3 -m cfubench list --preset mini

# Run, seal and grade one task (set the API key expected by the config)
export DEEPSEEK_API_KEY=...
python3 -m cfubench run-and-grade \
  --task crc32 --hw-lang spinal \
  --image cfubench/solver:p2 \
  --llm-config deepseek-flash \
  --opencode-bin opencode

# Run the whole Mini-5 preset in parallel
python3 -m cfubench benchmark --preset mini \
  --llm-config deepseek-flash \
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

Inside a solver workspace:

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

## Repository layout

| Path | Purpose |
| --- | --- |
| `cfubench/` | Benchmark CLI, sandbox, LLM proxy, grading worker, public selftest |
| `benchmark_docs/` | Design, contracts, sandbox and migration notes |
| `leaderboard/` | Reviewed results and static leaderboard builder |
| `agents/` | Legacy CFU design agent, reusable checks and tests |
| `skills/` | CFU design methodology, templates and reference flows |
| `sw/`, `benchmarks/` | Platform software and Embench workload submodules |

## Documentation

- [Pilot guide](benchmark_docs/pilot.md) — task details, sandbox, grading, and options
- [Design overview](benchmark_docs/README.md) — benchmark architecture and contracts
- [Prompt writing rules](docs/PROMPT.md) — task, runtime and repair prompt contract
- [CFU design guide](skills/cfu-designer/SKILL.md) — hardware methodology and templates
- [Legacy solver and experiments](agents/LEGACY.md)

## Contributing

Contributions, bug reports, and new benchmark tasks are welcome. Start with [AGENTS.md](AGENTS.md) for repository conventions and test commands. Benchmark changes should keep the public contract intact and preserve hidden verifier isolation.

## License

[MIT](LICENSE).
