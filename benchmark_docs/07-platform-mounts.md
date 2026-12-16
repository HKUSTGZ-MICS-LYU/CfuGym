# 07 · Mounting platform sources and toolchains

[Overview](README.md) · [Pilot](pilot.md) · [Sandbox boundaries](03-sandbox.md)

**Implementation status:** P1 is implemented in `cfubench/platform_snapshot.py`
and the managed OpenCode sandbox mounts the allowlisted snapshot at
`/platform/repo`; its manifest digest is recorded in `task.json` and
`recipe.json`. P2 is implemented as well: the Amaranth emitter lives in
`src/main/python/amaranth_cfu/`, `containers/cfubench/Dockerfile` builds the
immutable solver image with the allowlisted platform, pinned toolchains and
prewarmed caches, `run --image` uses the Docker sandbox, and
`cfubench/client/selftest` provides the public offline CRC32 self-test across
spinal, verilog and amaranth. P3's clean Zone B grading worker is implemented
for the Yosys path: `grade --image` runs reference/candidate builds, simulations
and Yosys observations in a fresh read-only, no-network container from the same
image, while Zone J validates the outputs and owns the verdict. Frozen SoC
inputs for the Vivado backend are staged and validated on the host after the
Yosys precheck; the full cross-language acceptance matrix and cold-replay
comparison remain verification work. The current Zone B worker uses one
container and one UID for reference, candidate generators, simulation and
Yosys; it isolates the host and eliminates toolchain drift, but does not defend
against a malicious Scala/Amaranth generator mutating the shared writable
scratch or grading harness. Reports record `worker_isolation:
"single-container"`; splitting generator/verification stages into separate
containers remains hardening work. The P2 image currently uses the source-build
SpinalHDL profile with prewarmed read-only dependency caches; prebuilding
SpinalHDL artifacts for `SPINALHDL_FROM_SOURCE=0` remains a future cold-start
optimization.

## Original pilot boundary

The pilot mounts only the task's public `/work` tree. A Spinal task therefore
contains `AgentCfu.scala`, `AgentCfuFiber.scala` and the interface library
`AgentCfuLib.scala`; Verilog and Amaranth have their matching editable files
and library. It does **not** contain the CPU, SoC, pipeline, `MiCoSoc.scala`,
`MiCoSocParam.scala`, the `sw` build system or `ext/SpinalHDL`.

That boundary prevents accidental source and grader leakage, but it also prevents
an Agent from reading the real platform implementation or running an honest
project build. The next step is to add an explicit, read-only platform view and
a pinned offline toolchain image, not to mount the development checkout or live
host directories.

## Separate three packages

| Package | Owner | Mount in solver (Zone A) | Content |
| --- | --- | --- | --- |
| Task | Task author / controller | `/work` read-write, declared files only | Masked workload sources, public headers, editable CFU files, `include/cfu_intrinsics.h` |
| Platform | Platform maintainer | `/platform/repo` read-only | Pinned public CPU/SoC/Spinal sources, `build.sbt`, `.jvmopts`, `project/`, required `sw` and Embench support build inputs |
| Toolchain | Platform maintainer | `/opt/toolchains` read-only | JDK/sbt, prewarmed read-only Coursier/Ivy/sbt-boot caches, RISC-V GCC, Verilator, Yosys, Amaranth Python runtime |

- **Vivado stays out of Zone A by default.** Commercial licenses, license keys,
  image size and run duration make Vivado inappropriate for an untrusted solver
  sandbox; Vivado remains a grader-side tool only, with frozen SoC inputs
  validated and run by Zone J after the Zone B Yosys precheck.
- `/scratch` is the writable build/test area (with `/tmp` bound to
  `/scratch/tmp` or backed by a bounded `tmpfs` plus `TMPDIR=/scratch/tmp` so
  JVM/GCC/Verilator scratch files do not exhaust memory or violate the
  writable-path contract).
- `/home/agent` is a per-run writable cache/state directory.
- The platform and toolchain mounts must never point at the live user checkout,
  live `~/.sbt`, `~/.cache` or host EDA installations.

## Platform snapshot

Build the platform snapshot by **inclusion (pure allowlist)** at a fixed
repository revision, never by copying the checkout and deleting secrets. Record
every included file hash, source commit, relevant submodule revision and the
allowlist in `platform.manifest.json`. Pinned tool versions and the image digest
belong to the OCI image configuration/labels. Start with this allowlist:

- `build.sbt`, `.jvmopts`, and `project/` (`build.properties`, `plugins.sbt`,
  `version.conf`, `Version.scala`, `AgentCfuSourceFilter.scala`);
- `src/main/scala/` (CPU, SoC, execution, memory, `vexiiriscv/test/` probe
  helpers imported by `MiCoSocSim`, and `AgentCfuLib.scala`; **not**
  `src/test/scala/`);
- `src/main/python/amaranth_cfu/` plus the relocated Amaranth-to-Verilog emitter
  (`src/main/python/amaranth_cfu/emit_agent_cfu_amaranth.py`), so `skills/`
  stays completely excluded and no build script depends on `skills/`;
- `ext/SpinalHDL/`:
  - **Preferred build profile (`SPINALHDL_FROM_SOURCE=0`):** prebuild and
    publish the pinned SpinalHDL artifacts (core, lib, sim, idslplugin) into a
    read-only local Ivy/Coursier repository under `/opt/toolchains`, while still
    mounting `ext/SpinalHDL/` read-only under `/platform/repo` for source
    reading. Record both the source revision and the loaded artifact digests in
    `platform.manifest.json`.
  - **Source-build profile (`SPINALHDL_FROM_SOURCE=1`):** because `build.sbt`
    compiles `ProjectRef(file(spinalHdlPath), ...)` and resolves
    `ext/SpinalHDL/idslplugin/target/.../spinalhdl-idsl-plugin_*.jar`, sbt
    writes under `ext/SpinalHDL/*/target/`. This profile requires a genuine
    copy-on-write layer (OCI container layer, kernel `overlayfs`, or
    `cp --reflink=auto`), never plain hardlinks that could mutate the host
    snapshot, plus prewarmed read-only Coursier/Ivy/sbt-boot caches in
    `/opt/toolchains` for all external dependencies in `build.sbt` and
    `project/plugins.sbt` (`scalatest`, `snakeyaml`, `jelf`, `jssc`,
    `sbt-assembly`, `sbt-repeat`, `sourcecode`, sbt launcher).
- `ext/rvls/bindings/jni` and `ext/rvls/bindings/spinal` required by
  `build.sbt`. The default simulation profile disables `--check-rvls` in
  `MiCoSocSim`, so `ext/riscv-isa-sim` (Spike) and `librvls.so` are not needed
  in the default snapshot;
- C/Embench build closure: `sw/Makefile`, `sw/MiCo-Lib/**`, `sw/embench/`
  (`boardsupport.c`, `boardsupport.h`, `embench_obs.h`), and the non-benchmark
  support sources `benchmarks/embench-iot/support/{beebsc.c,beebsc.h,support.h}`.

Do not infer the closure from directory names alone. Run a clean offline build
and simulation for each supported profile (`spinal`, `verilog`, `amaranth`),
then lock the verified minimal closure in `platform.manifest.json`. Where
read-only interface libraries (`AgentCfuLib.scala`, `AgentCfuAmaranthLib.py`)
also appear in `/work/design/`, both copies must be generated from the same
snapshot (byte-identical), with `/platform/repo` as the compilation source of
truth.

Explicitly exclude (and reject at snapshot build time):

- `.git`, submodule `.git` pointer files/metadata, build outputs (`target/`,
  `project/target/`, `simWorkspace/`), and **any symlink resolving outside the
  allowlist**;
- `agents/`, `cfubench/`, `benchmark_docs/`, `docs/`, `skills/`, `tools/`,
  `scripts/`, `docker/` and any release/grader code;
- `benchmarks/embench-iot/src/**`, `benchmarks/custom/**`,
  `benchmarks/PolyBenchC/**`, and any task's unmasked `verify_benchmark`
  implementation, private driver (`huffbench_harness.c`), reference answers or
  hidden tests;
- Non-closure `sw/` files (`sw/tests/`, `sw/llama2*`, `sw/main.c`), live result
  directories, private caches and credentials.

Original benchmark source trees cannot be mounted: their verifier bodies are
what `/work` masks. A public build profile must pair the task's masked sources
with a clearly labelled **public self-test stub/harness** (including a public
stub driver for tasks whose official harness is private, such as `huffbench`,
and keeping compatibility source patches such as `statemate` applied to `/work`
inputs).

## Mount layout and staging

Target sandbox layout (Zone A):

```text
/platform/repo        read-only public platform snapshot
/opt/toolchains       read-only pinned compilers, EDA binaries and prewarmed caches
/task/                read-only instruction and public spec (optional; pilot passes via CLI)
/work/                writable declared task deliverables (strict two-level tree)
/scratch/             per-run writable build copy, tests and EDA scratch
/tmp -> /scratch/tmp  per-run writable temp dir (or bounded tmpfs + TMPDIR=/scratch/tmp)
/home/agent/          per-run writable sbt/coursier/verilator runtime state
/run/cfubench/        existing check/submit control socket and bench client
```

The sandbox must not receive the host checkout, `~`, Docker socket, model keys,
Vivado licenses or the private result store. Platform and toolchain mounts are
read-only; only `/work`, `/scratch` (including `/tmp`) and `/home/agent` are
writable. Because `cfubench/runs.py` enforces a strict declared-file check on
`/work` at submission time, all build helpers and task instructions must direct
scratch files and build outputs to `/scratch` rather than `/work` (replacing
the pilot's current "Use `/tmp` for scratch files" wording once `/scratch` is
introduced).

Staging rules per hardware language inside `/scratch`:

- **Spinal:** keep the editable `AgentCfu.scala` and `AgentCfuFiber.scala`
  **outside** `src/main/scala/vexiiriscv/soc/mico/` (referenced from
  `/work/design/` or copied to `/scratch/design/`) when using the existing
  `AgentCfuSourceFilter` sbt overlay (`Compile/unmanagedSourceDirectories += ...`).
  Do **not** copy them into `src/main/scala/vexiiriscv/soc/mico/` while
  `AgentCfuSourceFilter` is active, because `AgentCfuSourceFilter.isRepoScaffold`
  drops any path ending in `src/main/scala/vexiiriscv/soc/mico/AgentCfu*.scala`.
- **Verilog:** pass `--agent-cfu-verilog /work/design/AgentCfuVerilog.v` (or a
  `/scratch` copy) to `GenAgentCfu`, `MiCoSocGen` and `MiCoSocSim`
  (`AgentCfuVerilogHost`).
- **Amaranth:** run the relocated Amaranth emitter against
  `/work/design/AgentCfuAmaranth.py` to generate `/scratch/.../AgentCfuVerilog.v`,
  then pass that file via `--agent-cfu-verilog`.
- **Workload C/headers:** stage `/work/src/*.c`, `/work/include/cfu_intrinsics.h`,
  public headers, `beebsc.c`, `boardsupport.c` and the public self-test stub
  into `/scratch/sw/` (never writing build outputs into `/work` and never
  staging private reference answers).

**OCI/Docker versus Bubblewrap:**

- **OCI/Docker is the required implementation for P2+ (full toolchain builds):**
  package the sanitized platform snapshot, pinned toolchains and prewarmed
  offline sbt/Coursier/Ivy caches into one immutable image (`image@sha256:...`),
  and give each run a fresh writable container layer.
- **Bubblewrap (`bwrap`) is suitable for P1 (read-only `/platform/repo` source
  view)** without claiming toolchain isolation. Because the current pilot
  adapter (`cfubench/opencode.py`) binds host `/usr` and `/bin` and puts
  `/usr/local/bin` on `PATH`, mounting `/opt/toolchains` into `bwrap` without
  further hardening will silently fall back to host toolchains. If `bwrap` is
  ever used as a local dev fallback for P2, it must drop `/usr/local/bin` from
  `PATH`, put `/opt/toolchains/bin` first, run startup assertions verifying that
  every required tool binary (`sbt`, `java`, `riscv64-unknown-elf-gcc`,
  `verilator`, `yosys`, `python3`) resolves under `/opt/toolchains`, and never
  use plain hardlinks (`cp -al`) from the read-only host snapshot into
  `/scratch/repo`.

## Self-test versus official check

Local self-tests in `/scratch` are allowed. They can compile the agent's CFU,
run Verilator/Yosys lint, run a public testbench, or execute a public stub
verifier. They are debugging evidence for the solver, never an official score:
the Agent can edit them and must never see the hidden oracle.

Official verification stays strictly aligned with
[03-sandbox.md](03-sandbox.md):

1. **`bench check` stays static and host-safe.** It performs only the fast,
   read-only admission preflight on the host without executing any candidate
   Scala, Python, Verilog or C code.
2. **Never run submitted code on the host broker, and never expose hidden
   verifiers before sealing.** Executing `sbt`, `emit_agent_cfu_amaranth.py`
   (which `exec()`s user Python), `make` or Verilator inside the host broker
   process would violate the Zone A / Controller boundary; restoring the real
   `verify_benchmark` during `bench check` would permit iterative oracle probing
   and side-channel leaks before submission. If remote build/sim feedback is
   ever added for thin solvers that lack local tools, it must dispatch to an
   **unprivileged, disposable Zone B worker** running **public self-test stubs
   only**, with asynchronous job handling rather than blocking the synchronous
   control socket lock.
3. **`bench submit` freezes the answer; `grade` evaluates once in Zone B.**
   Final grading rebuilds the sealed receipt in a clean, unprivileged Zone B
   worker started from the exact same pinned platform/toolchain manifest, with
   the hidden verifier and (when configured) Vivado available only in Zone B /
   compared in Zone J.

## Manifest, resource and leakage controls

- **Manifest binding and practical verification:**
  - Record `platform.manifest_digest` (and the immutable `image_digest` for OCI
    runs) in `task.json`, `recipe.json` and every `bench_<uuid>.json` grade
    report.
  - At session start, verify the immutable OCI image digest plus the digest of
    `platform.manifest.json` and read-only mount flags (rather than rehashing
    multi-gigabyte `/opt/toolchains` trees on every invocation). Refuse `grade`
    replay if the platform/toolchain manifest differs from the recorded task
    manifest unless an explicit local override is passed.
- **Filesystem and cache isolation:**
  - Bind `/platform/repo` and `/opt/toolchains` read-only; reject writes outside
    `/work`, `/scratch` (including `/tmp`) and `/home/agent`.
  - Keep one writable scratch/cache per run; never share writable caches across
    runs or expose host caches containing private artifacts.
- **Compute and concurrency limits:**
  - Enforce CPU, memory, PID, disk and wall-time limits with a real container/VM
    or cgroup supervisor; Bubblewrap alone is not a complete resource boundary.
  - Keep the existing `sbt_guard` lock, isolated simulator slots and Vivado slot
    pool for host-managed grading workers; in-sandbox builds still need a
    per-build watchdog and concurrency cap.
- **Network isolation:**
  - Mount no network by default. With a host model proxy, expose only the
    controlled proxy route when the backend supports it; the current Bubblewrap
    `--allow-network` shares the entire host network namespace and remains a
    development-only exception.

## Rollout

1. **P1 · Read-only platform view (Bubblewrap / OCI):**
   - Implement the allowlist-based snapshot builder with symlink-escape checks
     and `platform.manifest.json`.
   - Mount `/platform/repo` read-only in Zone A without changing the host
     grading path.
   - Verify `AgentCfuLib.scala` / `AgentCfuAmaranthLib.py` match `/work/design/`
     byte-for-byte.
2. **P2 · Immutable OCI public build & self-test profile:**
   - Relocate the Amaranth emitter out of `skills/` into the platform closure.
   - Build one immutable OCI image containing `/platform/repo`, pinned
     toolchains (JDK/sbt, prewarmed offline Coursier/Ivy caches, RISC-V GCC,
     Verilator, Yosys, Amaranth — no Vivado) and `/scratch` build/sim helpers.
   - Prove offline compilation and public-stub simulation inside `/scratch` for
     at least `crc32` across `spinal` (with `AgentCfuSourceFilter` overlay),
     `verilog` (`--agent-cfu-verilog`) and `amaranth` (emit +
     `--agent-cfu-verilog`), while `/work` remains free of build artifacts.
3. **P3 · Reproducible clean-worker grading (Zone B / J):**
   - Run final `grade` in a fresh, unprivileged Zone B container built from the
     same `platform.manifest.json` / `image_digest`, mounting the private
     verifier (and optional Vivado) only inside grading.
   - Bind `platform.manifest_digest` into task/grade records and verify that the
     mounted platform does not alter reference scores, leak private markers, or
     enable cheating.

   Implemented core: `cfubench/worker/grade_worker.py` is mounted read-only at
   `/opt/cfubench-grade`, runs with `/grade/input` read-only and `/grade/out`
   writable, and emits raw observations. `cfubench/docker_grade.py` performs
   static admission before starting the container, binds the immutable image
   ID, validates platform/image drift, and independently re-parses the
   observations on the host. The image has `/grade/input`, `/grade/out` and
   `/opt/cfubench-grade` mountpoints; only the public solver image is reused, so
   the private verifier never enters the Zone A solver image or `/work`.

Acceptance tests for P1: `/platform/repo` contains the pinned CPU/SoC,
`build.sbt`, `.jvmopts`, `project/`, `sw/Makefile`, `sw/MiCo-Lib`, `sw/embench`,
`benchmarks/embench-iot/support/{beebsc.c,beebsc.h,support.h}`,
`ext/rvls/bindings/{jni,spinal}` and `ext/SpinalHDL` sources; no
`benchmarks/embench-iot/src`, `benchmarks/custom`, `benchmarks/PolyBenchC`,
`agents`, `cfubench`, `skills`, `sw/tests`, hidden keys, `.git` metadata or
out-of-tree symlinks exist; writes to `/platform/repo` fail; `/work` still
contains only the declared public task files; and the existing `bench check` /
`bench submit` protocol works unchanged.
