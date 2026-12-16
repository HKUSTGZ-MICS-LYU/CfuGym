# 07 · Mounting platform sources and toolchains

[Overview](README.md) · [Pilot](pilot.md) · [Sandbox boundaries](03-sandbox.md)

## Current boundary

The pilot mounts only the task's public `/work` tree. A Spinal task therefore
contains `AgentCfu.scala`, `AgentCfuFiber.scala` and the interface library
`AgentCfuLib.scala`; Verilog and Amaranth have their matching editable files
and library. It does **not** contain the CPU, SoC, pipeline, `MiCoSoc.scala`,
`MiCoSocParam.scala`, the `sw` build system or `ext/SpinalHDL`.

That boundary prevents accidental source and grader leakage, but it also prevents
an Agent from reading the real platform implementation or running an honest
project build. The next step is to add an explicit, read-only platform view,
not to mount the development checkout or the live `ext/` directories.

## Separate three packages

| Package | Owner | Mount in solver | Content |
| --- | --- | --- | --- |
| Task | Task author / controller | `/work` read-write, declared files only | Masked workload sources, public headers, editable CFU files, `include/cfu_intrinsics.h` |
| Platform | Platform maintainer | `/platform/repo` read-only | Pinned public CPU/SoC/Spinal sources, `build.sbt`, `project/`, required `sw/MiCo-Lib` build inputs |
| Toolchain | Platform maintainer | `/opt/toolchains` read-only | JDK/sbt, RISC-V GCC, Verilator, Yosys, optional Vivado, pinned runtime libraries and prewarmed caches |

`/scratch` is the only writable build/test area. `/home/agent` is a per-run
writable cache directory. The platform and toolchain mounts must never be the
live user checkout or the live `~/.sbt`, `~/.cache` or EDA installation.

## Platform snapshot

Create a sanitized snapshot at the fixed repository revision and record every
file, gitlink, license and tool version in `platform.manifest.json`. Start
with these allowlisted directories:

- `build.sbt`, `project/` (build definitions and `AgentCfuSourceFilter.scala`);
- `src/main/scala/` (CPU, SoC, execution, memory, tests and `AgentCfuLib.scala`);
- `src/main/python/amaranth_cfu/`;
- `ext/SpinalHDL/` if the build runs with `SPINALHDL_FROM_SOURCE=1`, including
  its IDSL plugin sources/build artifacts; or a pinned prebuilt SpinalHDL
  bundle if the build profile explicitly selects it;
- `ext/rvls/` bindings required by the default `build.sbt`, and any other
  `ext/*` directory proven necessary by the selected simulation profile;
- the required `sw/Makefile`, `sw/MiCo-Lib/**` and only the board/build inputs
  needed by the task workspace.

Do not infer the closure from directory names alone. Run a clean build and
simulation for each supported profile, then record the minimal closure in the
manifest. `ext/SpinalHDL` source is public and can be mounted read-only for
both reading and compilation; if a prebuilt artifact is used, keep the source
snapshot and record which artifact the compiler actually loaded.

Explicitly exclude:

- `.git`, submodule metadata and build outputs;
- `agents/`, `agents/tests/`, `agents/llm_configs/`, `benchmark_docs/`,
  `docs/`, `tools/`, `scripts/`, `docker/` and release/grader code;
- `benchmarks/embench-iot/src/**` and any task's unmasked `verify_benchmark`
  implementation, reference answers or hidden tests;
- live result directories, caches containing private runs and credentials.

The original Embench source tree cannot be mounted: its verifier bodies are
exactly what `/work` masks. A public build profile must use the task's masked
sources plus a clearly labelled **public self-test stub/harness**, or ask the
host broker to run the real verifier privately.

## Mount layout and staging

Suggested sandbox layout:

```text
/platform/repo        read-only public platform snapshot
/opt/toolchains       read-only pinned compiler/EDA binaries and libraries
/task/                read-only instruction and public specification
/work/                writable declared task deliverables (current contract)
/scratch/             per-run writable build copy, tests and EDA scratch
/home/agent/          per-run writable sbt/coursier/verilator caches
/run/cfubench/        existing check/submit control socket and bench client
```

The sandbox should not receive the host checkout, `~`, Docker socket, model
keys or the private result store. Platform and toolchain mounts are read-only;
only `/work`, `/scratch` and `/home/agent` are writable.

For local Bubblewrap runs, mount the sanitized snapshot read-only and construct
a writable build tree under `/scratch/repo`. Copy-on-write or hardlink-safe
overlay is preferable to copying `ext/SpinalHDL` for every run. Then overlay
the task's editable files into the corresponding platform paths:

- Spinal: `design/AgentCfu.scala`, `AgentCfuFiber.scala` into
  `src/main/scala/vexiiriscv/soc/mico/` using the existing source-filter/overlay
  convention;
- Verilog/Amaranth: place the editable file where `GenAgentCfu`/the native
  host expects it, or use the existing explicit command-line overlay option;
- workload C/headers: stage only the `cfu` configuration needed for local
  self-tests; never stage private reference answers.

OCI/Docker is the preferred reproducible implementation when a full toolchain
is required: build one image with the platform snapshot and toolchains, and
use a fresh writable container layer per run. Bubblewrap remains the
development fallback; it must not silently fall back to the host toolchain.

## Self-test versus official check

Local self-tests in `/scratch` are allowed. They can compile the agent's CFU,
run a public testbench, or use a public stub verifier. They are evidence for
the solver, never an official score: the Agent can edit them and must not be
able to read the hidden oracle.

Official verification stays outside the editable sbt tree:

1. `bench check` keeps the fast, static admission preflight.
2. Add a separate `bench check --deep` or `bench build`/`bench sim` request to
   the host broker if real toolchain feedback is needed without exposing the
   hidden verifier. The broker restores the reference verifier in a private
   workspace, applies check budgets and timeouts, and returns sanitized logs,
   pass/fail and metrics.
3. `bench submit` still freezes the answer; final `grade --trusted-local` uses
   a clean worker with the same pinned platform/toolchain manifest and the
   private verifier.

This distinction matters: exposing the full original Embench source would leak
the verifier body; compiling the masked source in `/work` does not give a
meaningful official verifier. A public stub can only support local debugging.

## Resource and leakage controls

- Bind platform and toolchains read-only; reject writes outside `/work`,
  `/scratch` and `/home/agent`.
- Keep one writable scratch/cache per run; do not share caches between runs or
  expose host caches that contain private artifacts.
- Apply CPU, memory, PID, disk and wall-time limits with a real sandbox/VM or
  cgroup supervisor; Bubblewrap alone is not a complete resource boundary.
- Keep the existing sbt workspace lock, isolated simulator slots and Vivado
  slot pool for host-side checks; in-sandbox builds still need a per-build
  watchdog and concurrency limit.
- Mount no network by default. With a host model proxy, share only the
  controlled proxy route when the backend allows it; the current Bubblewrap
  `--allow-network` shares the whole host network and is a development-only
  exception.
- Hash and verify the platform/toolchain manifest at session start; log the
  manifest digest with every result. Do not mount a writable live checkout.

## Rollout

1. **P1 · Read-only platform view:** build the sanitized snapshot, add
   `platform.manifest.json`, mount `/platform/repo` read-only and prove that a
   solver can read CPU/SoC/SpinalHDL sources but cannot reach hidden verifier
   sources or write the platform.
2. **P2 · Public build profile:** add the minimal toolchain bundle and a
   `/scratch` build/sim helper for at least CRC32 and one Spinal/Verilog/Amaranth
   case. Keep the verifier public-stub only for this profile.
3. **P3 · Host deep check:** add a budgeted host-broker request for official
   build/simulation feedback with sanitized outputs, if local public builds are
   insufficient.
4. **P4 · Reproducible grading:** run final grading in a clean worker from the
   same platform/toolchain manifest and verify the new platform contents do
   not change scores, help cheat, or leak private data.

Acceptance tests for P1: `/platform/repo` contains the pinned CPU/SoC and
`ext/SpinalHDL` sources; no `benchmarks/embench-iot/src`, `agents`, hidden
keys or `.git` exists; writes to platform and toolchain paths fail; `/work`
still contains only the public task files; and the existing check/submit
protocol works unchanged.
