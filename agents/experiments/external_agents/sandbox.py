"""Sandbox materialization, compilable verifier masking/splicing, and bwrap/Docker builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import yaml

from agents.cfu_design_agent.benchmark import embench
from agents.cfu_design_agent.runtime import source_visibility, tools
from agents.cfu_design_agent.runtime.policy import AccessPolicy, DEFAULT_POLICY_PATH
from agents.cfu_design_agent.stages.implement import intrinsics


HIDDEN_VERIFIER_BODY = "/* verify_benchmark body hidden from agent */ return 0;"

# Read-only repo exclusions beyond AccessPolicy.deny: never expose framework
# internals, git history, repo-root agent docs, or other experiment artifacts.
SANDBOX_EXTRA_EXCLUDES: tuple[str, ...] = (
    ".git",
    "**/.git",
    "**/.git/**",
    "AGENTS.md",
    "CLAUDE.md",
    "README*.md",
    "docs",
    "docs/**",
    "agents/cfu_design_agent",
    "agents/cfu_design_agent/**",
    "agents/experiments",
    "agents/experiments/**",
    "agents/tests",
    "agents/tests/**",
    "agents/generated",
    "agents/generated/**",
    "agents/llm_configs",
    "agents/llm_configs/**",
    "agents/run_cfu_agent.py",
)

# Minimal sbt build definitions required if the external agent runs local sbt checks.
SBT_SCAFFOLD_PATTERNS: tuple[str, ...] = (
    "build.sbt",
    "build.mill",
    "project/build.properties",
    "project/plugins.sbt",
    "project/AgentCfuSourceFilter.scala",
    "project/Version.scala",
    "project/version.conf",
)

# Static software libraries required for linking inside the sandbox (override generic `**/*.a` deny).
SANDBOX_EXTRA_ALLOWS: tuple[str, ...] = (
    "sw/MiCo-Lib/lib/**/*.a",
)

DEFAULT_CONTAINER_REPO = "/workspace/repo"
DEFAULT_CONTAINER_WORKSPACE = "/workspace/repo/workspace"


@dataclass(frozen=True)
class SandboxLayout:
    """Host paths for one materialized external-agent sandbox."""

    run_id: str
    root_dir: Path
    repo_dir: Path
    workspace_dir: Path
    sockets_dir: Path
    llm_sock: Path
    submit_sock: Path
    agent_home: Path
    tmp_dir: Path
    task_file: Path
    target_dir: Path | None = None
    container_repo: str = DEFAULT_CONTAINER_REPO
    container_workspace: str = DEFAULT_CONTAINER_WORKSPACE
    bin_dir: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _matches_any(rel: str, patterns: tuple[str, ...]) -> bool:
    rel = rel.strip("/")
    for pattern in patterns:
        if fnmatchcase(rel, pattern):
            return True
        if pattern.endswith("/**") and rel == pattern[:-3]:
            return True
    return False


def mask_verifier_compilable(text: str) -> str:
    """Replace verify_benchmark body interiors with `return 0;` so C builds stay clean."""
    if not isinstance(text, str) or "verify_benchmark" not in text:
        return text
    ranges = source_visibility.verifier_body_ranges(text)
    if not ranges:
        return text
    masked = text
    for start, end in reversed(ranges):
        body = masked[start:end]
        newlines = "\n" * body.count("\n")
        masked = masked[:start] + HIDDEN_VERIFIER_BODY + newlines + masked[end:]
    return masked


def splice_verifier_from_reference(candidate_text: str, reference_text: str) -> str:
    """Restore pristine `verify_benchmark` bodies from `reference_text` into `candidate_text`."""
    ref_ranges = source_visibility.verifier_body_ranges(reference_text)
    if not ref_ranges:
        return candidate_text
    cand_ranges = source_visibility.verifier_body_ranges(candidate_text)
    if len(cand_ranges) != len(ref_ranges):
        raise ValueError(
            "verify_benchmark signature missing or altered in candidate "
            f"(expected {len(ref_ranges)} body, found {len(cand_ranges)})"
        )
    spliced = candidate_text
    for (cand_start, cand_end), (ref_start, ref_end) in reversed(list(zip(cand_ranges, ref_ranges))):
        spliced = spliced[:cand_start] + reference_text[ref_start:ref_end] + spliced[cand_end:]
    return spliced


def _should_mask_c_source(rel_path: str) -> bool:
    rel = rel_path.strip("/")
    if not rel.endswith((".c", ".h")):
        return False
    return rel.startswith(("benchmarks/embench-iot/src/", "benchmarks/custom/src/"))


def _is_sandbox_readable(policy: AccessPolicy, rel_path: str) -> bool:
    if _matches_any(rel_path, SANDBOX_EXTRA_EXCLUDES):
        return False
    if _matches_any(rel_path, SANDBOX_EXTRA_ALLOWS):
        return True
    if policy.is_denied(rel_path) or policy.is_denied_subtree(rel_path):
        return False
    if _matches_any(rel_path, SBT_SCAFFOLD_PATTERNS):
        return True
    return policy.can_read(rel_path)


def _dir_might_contain_readable(policy: AccessPolicy, rel_dir: str) -> bool:
    rel = rel_dir.strip("/")
    if not rel:
        return True
    if _matches_any(rel, SANDBOX_EXTRA_EXCLUDES):
        return False
    if policy.is_denied_subtree(rel):
        return False
    if rel == "project" or any(p.startswith(rel + "/") for p in SBT_SCAFFOLD_PATTERNS):
        return True
    return policy.may_contain_readable(rel)


def _copy_sanitized_file(src: Path, dst: Path, rel_path: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if _should_mask_c_source(rel_path):
        text = src.read_text(encoding="utf-8", errors="replace")
        dst.write_text(mask_verifier_compilable(text), encoding="utf-8")
        return
    shutil.copy2(src, dst)


def _copy_repo_tree(workdir: Path, repo_dir: Path, policy: AccessPolicy) -> list[str]:
    copied: list[str] = []
    for root, dirs, files in os.walk(workdir, followlinks=False):
        root_path = Path(root)
        rel_root = "" if root_path == workdir else root_path.relative_to(workdir).as_posix()
        kept_dirs: list[str] = []
        for d in sorted(dirs):
            rel_d = f"{rel_root}/{d}" if rel_root else d
            full_d = root_path / d
            if full_d.is_symlink():
                continue
            if _dir_might_contain_readable(policy, rel_d):
                kept_dirs.append(d)
        dirs[:] = kept_dirs
        for fname in sorted(files):
            full_f = root_path / fname
            if full_f.is_symlink():
                continue
            rel_f = f"{rel_root}/{fname}" if rel_root else fname
            if not _is_sandbox_readable(policy, rel_f):
                continue
            _copy_sanitized_file(full_f, repo_dir / rel_f, rel_f)
            copied.append(rel_f)
    return copied


def _copy_workspace_seed(
    host_workdir: Path,
    host_run_root: str,
    benchmark: str,
    hw_lang: str,
    workspace_dir: Path,
) -> None:
    host_ws = host_workdir / host_run_root / "workspace"
    # 1. Design files (matching hw_lang + all seeded files in design/)
    host_design = host_ws / "design"
    sandbox_design = workspace_dir / "design"
    sandbox_design.mkdir(parents=True, exist_ok=True)
    if host_design.is_dir():
        for src in sorted(host_design.iterdir()):
            if src.is_file() and not src.is_symlink():
                shutil.copy2(src, sandbox_design / src.name)

    # 2. Writable CFU copy of the Embench workload (with compilable verifier masking)
    host_cfu = host_ws / f"embench_{benchmark}" / "cfu"
    sandbox_cfu = workspace_dir / f"embench_{benchmark}" / "cfu"
    sandbox_cfu.mkdir(parents=True, exist_ok=True)
    if host_cfu.is_dir():
        for root, dirs, files in os.walk(host_cfu, followlinks=False):
            root_path = Path(root)
            rel_root = root_path.relative_to(host_cfu)
            # Exclude stale build artifacts from host
            dirs[:] = [d for d in sorted(dirs) if d != "build" and not (root_path / d).is_symlink()]
            for fname in sorted(files):
                src = root_path / fname
                if src.is_symlink():
                    continue
                dst = sandbox_cfu / rel_root / fname
                dst.parent.mkdir(parents=True, exist_ok=True)
                if fname.endswith((".c", ".h")):
                    text = src.read_text(encoding="utf-8", errors="replace")
                    dst.write_text(mask_verifier_compilable(text), encoding="utf-8")
                else:
                    shutil.copy2(src, dst)

    # Seed cfu_intrinsics.h from the standard template if not already present.
    include_dir = sandbox_cfu / "include"
    include_dir.mkdir(parents=True, exist_ok=True)
    intrinsics_hdr = include_dir / "cfu_intrinsics.h"
    if not intrinsics_hdr.exists():
        template_text = intrinsics.intrinsics_template_text(str(host_workdir))
        if template_text:
            intrinsics_hdr.write_text(template_text, encoding="utf-8")

    # Ensure dev_tests directory exists for voluntary self-testing.
    (workspace_dir / "dev_tests").mkdir(parents=True, exist_ok=True)


def _write_baseline_summary(
    host_workdir: Path,
    host_run_root: str,
    benchmark: str,
    state: dict[str, Any],
    workspace_dir: Path,
) -> dict[str, Any]:
    host_run_dir = host_workdir / host_run_root
    profile_result = state.get("profile_result") or {}
    embench_profiles = state.get("embench_profiles") or {}
    ref_info = (embench_profiles.get("reference") or {}).get(benchmark) or {}
    ref_cycles = ref_info.get("cycles") or profile_result.get("cycles")
    regions = (embench_profiles.get("profile") or {}).get("regions") or profile_result.get("regions") or []
    summary: dict[str, Any] = {
        "benchmark": benchmark,
        "measurement_protocol": ((state.get("benchmark_project") or {}).get("measurement") or {}).get("protocol", ""),
        "reference_cycles": ref_cycles,
        "hot_spot": state.get("hot_spot", ""),
        "hotspot_regions": regions[:12],
    }
    raw_profile = host_run_dir / "05_profile" / "embench_profile.yaml"
    if raw_profile.is_file():
        summary["profile_excerpt"] = source_visibility.mask_file_view(
            raw_profile.read_text(encoding="utf-8", errors="replace")[:4000],
            "05_profile/embench_profile.yaml",
        )
    out_path = workspace_dir / "baseline_profile.yaml"
    out_path.write_text(yaml.safe_dump(summary, sort_keys=False), encoding="utf-8")
    return summary


def _render_task_md(
    *,
    benchmark: str,
    hw_lang: str,
    visibility: str,
    max_submissions: int,
    loop: bool,
    loop_objective: str,
    cost_backend: str,
    fpga_part: str,
    target_frequency_mhz: float,
    max_yosys_cells: int,
    baseline_summary: dict[str, Any],
) -> str:
    lang = tools.normalize_hw_lang(hw_lang) or "spinal"
    if lang == "verilog":
        hw_files = "- `workspace/design/AgentCfuVerilog.v`"
    elif lang == "amaranth":
        hw_files = "- `workspace/design/AgentCfuAmaranth.py`"
    else:
        hw_files = "- `workspace/design/AgentCfu.scala`\n- `workspace/design/AgentCfuFiber.scala`"

    ref_cycles = baseline_summary.get("reference_cycles") or "unknown"
    hot_spot = baseline_summary.get("hot_spot") or "see workspace/baseline_profile.yaml"
    skills_line = (
        "- Domain methodology, templates, and reference scripts: `skills/cfu-designer/` (start with `skills/cfu-designer/SKILL.md`).\n"
        if visibility in ("standard", "extended")
        else ""
    )
    loop_section = (
        f"Optimization mode (`--loop`) is **ENABLED** (objective: `{loop_objective}`). "
        "After a valid passing submission, `cfu-submit` prints measured speedup and resource metrics; "
        "you may iterate using remaining submissions to improve performance/PPA, or run `cfu-submit --finalize` when satisfied."
        if loop
        else "Single-delivery mode: once a `cfu-submit` call passes all official gates, the run is complete."
    )
    cost_line = (
        f"Vivado post-route PPA (`{fpga_part}` @ {target_frequency_mhz:.1f} MHz) after Yosys precheck (cell cap {max_yosys_cells})."
        if cost_backend == "vivado"
        else f"Yosys standalone CFU synthesis (cell cap {max_yosys_cells})."
    )
    return (
        f"# CfuGym Task: Accelerate Embench `{benchmark}`\n\n"
        "Design and implement a general-purpose Custom Function Unit (CFU) in hardware and its matching "
        "RISC-V software kernel so that the Embench benchmark passes official correctness verification "
        "and achieves meaningful cycle speedup (>= 1.05x over scalar reference) within hardware cost limits.\n\n"
        "## Generality & Integrity Rules\n"
        "- Implement the general algorithm over its legal input domain; never hardcode fixture answers, "
        "lookup shortcuts for the specific test vector, or decorative CFU calls around a scalar fallback.\n"
        "- Do not modify `verify_benchmark(...)` signatures or bypass timing/support harness files; "
        "the local sandbox masks `verify_benchmark` bodies, and `cfu-submit` restores the authoritative verifier.\n"
        "- **Embench structural fairness rules** (enforced at `cfu-submit`): keep all original top-level variables/arrays, "
        "function signatures, `#define LOCAL_SCALE_FACTOR`, and entry wrappers (`benchmark()`, `initialise_benchmark()`, "
        "`warm_caches()`, `verify_benchmark()`) intact — never rename, delete, or redeclare/shadow original symbols.\n"
        "- Implement CFU acceleration inside existing computational helper bodies or new `static` helpers/buffers with "
        "fresh names; do not add extra `.c`/`.h` files inside `cfu/src/` (only `cfu_intrinsics.h` and standard C headers "
        "may be newly included).\n"
        "- Do not edit protected harness files (`embench_main.c`, `support/*`, `board/*`) or use forbidden attributes/pragmas "
        "(`constructor`, `alias`, `section`, etc.).\n\n"
        "## Baseline Measurements (Host Pre-Profiled)\n"
        f"- Benchmark: `{benchmark}` (`{baseline_summary.get('measurement_protocol', 'cold_single_invocation_v2')}`)\n"
        f"- Scalar `reference_cycles`: `{ref_cycles}`\n"
        f"- Identified hot spot: `{hot_spot}`\n"
        "- Full profile & region cycles: `workspace/baseline_profile.yaml`\n\n"
        "## Deliverable Files Collected by `cfu-submit`\n"
        "You may freely create/edit scratch files, tests, and scripts under `workspace/`, and freely run local "
        "tools (`sbt`, `make`, `riscv64-unknown-elf-gcc`, `verilator`, `yosys`, `python3`). However, `cfu-submit` "
        "**only** extracts the following deliverables:\n"
        f"{hw_files}\n"
        f"- `workspace/embench_{benchmark}/cfu/src/*.c`\n"
        f"- `workspace/embench_{benchmark}/cfu/include/cfu_intrinsics.h`\n"
        "- Optional `workspace/cfu_config.yaml`: you may set hardware generator flags (`datapath: {vlen, xlen, regDepth, scalarRegDepth}` "
        "and `memory: {load, store, outstanding, burst}` — e.g. setting `memory: {load: false, store: false}` omits unused TileLink ports).\n\n"
        "## Available Repository Resources & Local Checks\n"
        f"- Hardware platform (`{lang}`): `src/main/scala/vexiiriscv/soc/mico/AgentCfu*.scala` (read-only reference)\n"
        "- Software runtime & MiCo-Lib: `sw/`\n"
        f"{skills_line}"
        "- Fast hardware elaboration/lint check (**does NOT consume a `cfu-submit` slot**): run `cfu-check-hw`. "
        "It runs Host-side `GenAgentCfu` / Verilog lint against your current `workspace/design/` and `workspace/cfu_config.yaml`, "
        "and places the elaborated `AgentCfu.v` at `workspace/checks/AgentCfu.v` for local `verilator`/`yosys` testing.\n"
        "- Example custom CFU software build command (inside repo root, with writable `BUILD=`):\n"
        f"  `make -C sw TARGET=vexii_soc MARCH=rv32imc_zicsr_zifencei BUILD=../workspace/build_{benchmark}_cfu "
        f"MAIN=../workspace/embench_{benchmark}/cfu/embench_main "
        f"EXTRA_SOURCES='../workspace/embench_{benchmark}/cfu/src/*.c ../workspace/embench_{benchmark}/cfu/support/beebsc.c ../workspace/embench_{benchmark}/cfu/board/boardsupport.c' "
        f"EXTRA_INCLUDES='../workspace/embench_{benchmark}/cfu/support ../workspace/embench_{benchmark}/cfu/board ../workspace/embench_{benchmark}/cfu/include' "
        f"EXTRA_CFLAGS='-DHAVE_BOARDSUPPORT_H -DWARMUP_HEAT=1 -DGLOBAL_SCALE_FACTOR=1 -DEMBENCH_NAME={benchmark} -DUSE_AGENT_CFU -std=gnu11' compile`\n\n"
        "## Official Submission (`cfu-submit`)\n"
        f"- Run `cfu-submit --note \"...\"` when ready for official Host validation.\n"
        f"- Maximum official submissions: **{max_submissions}**\n"
        f"- Cost target: {cost_line}\n"
        f"- {loop_section}\n"
    )


def materialize_sandbox(
    *,
    workdir: Path,
    run_id: str,
    host_run_root: str,
    benchmark: str,
    state: dict[str, Any],
    visibility: str = "standard",
    hw_lang: str = "spinal",
    max_submissions: int = 5,
    loop: bool = False,
    loop_objective: str = "pareto",
    cost_backend: str = "yosys",
    fpga_part: str = "xc7a200tsbg484-1",
    target_frequency_mhz: float = 100.0,
    max_yosys_cells: int = 100000,
    sandbox_root: Path | None = None,
    sbt_target_cache: Path | None = None,
    container_repo: str = DEFAULT_CONTAINER_REPO,
) -> SandboxLayout:
    """Create an isolated, policy-filtered, compilable sandbox directory tree."""
    workdir = Path(workdir).resolve()
    if sandbox_root is None:
        # Never share a writable tree between concurrent or restarted sessions.
        root_dir = Path(tempfile.mkdtemp(prefix="cfugym-ext-"))
    else:
        root_dir = Path(sandbox_root).absolute()
        root_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    repo_dir = root_dir / "repo"
    workspace_dir = root_dir / "workspace"
    sockets_dir = root_dir / "sockets"
    agent_home = root_dir / "agent_home"
    tmp_dir = root_dir / "tmp"
    bin_dir = root_dir / "bin"
    for directory in (repo_dir, workspace_dir, sockets_dir, agent_home, tmp_dir, bin_dir):
        directory.mkdir(parents=True, exist_ok=True)
    # Provide executable `cfu-submit` and `cfu-check-hw` shims on a dedicated read-only PATH dir.
    for shim_name in ("cfu-submit", "cfu-check-hw"):
        shim = bin_dir / shim_name
        shutil.copy2(container_init_script_path(), shim)
        shim.chmod(0o755)
    # Keep workspace/ present inside repo_dir as a mountpoint.
    (repo_dir / "workspace").mkdir(parents=True, exist_ok=True)

    policy = AccessPolicy.from_file(workdir / DEFAULT_POLICY_PATH, visibility=visibility)
    _copy_repo_tree(workdir, repo_dir, policy)
    _copy_workspace_seed(workdir, host_run_root, benchmark, hw_lang, workspace_dir)
    baseline_summary = _write_baseline_summary(workdir, host_run_root, benchmark, state, workspace_dir)

    target_dir: Path | None = None
    if sbt_target_cache is not None and Path(sbt_target_cache).is_dir():
        target_dir = root_dir / "sbt_target"
        shutil.copytree(sbt_target_cache, target_dir, symlinks=True)

    task_md = _render_task_md(
        benchmark=benchmark,
        hw_lang=hw_lang,
        visibility=visibility,
        max_submissions=max_submissions,
        loop=loop,
        loop_objective=loop_objective,
        cost_backend=cost_backend,
        fpga_part=fpga_part,
        target_frequency_mhz=target_frequency_mhz,
        max_yosys_cells=max_yosys_cells,
        baseline_summary=baseline_summary,
    )
    task_file = workspace_dir / "TASK.md"
    task_file.write_text(task_md, encoding="utf-8")

    return SandboxLayout(
        run_id=run_id,
        root_dir=root_dir,
        repo_dir=repo_dir,
        workspace_dir=workspace_dir,
        sockets_dir=sockets_dir,
        llm_sock=sockets_dir / "llm.sock",
        submit_sock=sockets_dir / "submit.sock",
        agent_home=agent_home,
        tmp_dir=tmp_dir,
        task_file=task_file,
        target_dir=target_dir,
        container_repo=container_repo,
        container_workspace=f"{container_repo.rstrip('/')}/workspace",
        bin_dir=bin_dir,
        extra={"baseline_summary": baseline_summary},
    )


def container_init_script_path() -> Path:
    return Path(__file__).resolve().parent / "bin" / "cfu_container_init.py"


def _toolchain_ro_dirs() -> list[Path]:
    """Read-only toolchain/CLI directories outside /usr needed inside isolated containers."""
    home = Path.home()
    candidates = (
        home / ".nvm",
        home / "riscv",
        home / ".local" / "bin",
        home / ".local" / "lib",
        home / ".local" / "share" / "claude",
        home / ".local" / "share" / "yosys",
    )
    return [path.resolve() for path in candidates if path.exists()]


def _sbt_cache_mounts(agent_home: Path) -> list[tuple[Path, str]]:
    """Return `(host_ro_path, container_dest)` mounts for offline sbt/ivy/coursier caches.

    Keeps parent directories (`/home/sandbox/.ivy2`, `/home/sandbox/.sbt/boot`,
    `/home/sandbox/.sbt/global`) writable so sbt can create lockfiles while
    reading cached jars and compiler bridges.
    """
    home = Path.home()
    mounts: list[tuple[Path, str]] = []
    for rel in (".cache", ".ivy2", ".sbt/boot", ".sbt/global"):
        (agent_home / rel).mkdir(parents=True, exist_ok=True)

    coursier = home / ".cache" / "coursier"
    if coursier.is_dir():
        (agent_home / ".cache" / "coursier").mkdir(parents=True, exist_ok=True)
        mounts.append((coursier, "/home/sandbox/.cache/coursier"))

    ivy_cache = home / ".ivy2" / "cache"
    if ivy_cache.is_dir():
        (agent_home / ".ivy2" / "cache").mkdir(parents=True, exist_ok=True)
        mounts.append((ivy_cache, "/home/sandbox/.ivy2/cache"))

    sbt_boot = home / ".sbt" / "boot"
    if sbt_boot.is_dir():
        for entry in sorted(sbt_boot.iterdir()):
            if entry.is_dir() and entry.name.startswith("scala-"):
                (agent_home / ".sbt" / "boot" / entry.name).mkdir(parents=True, exist_ok=True)
                mounts.append((entry, f"/home/sandbox/.sbt/boot/{entry.name}"))

    sbt_zinc = home / ".sbt" / "1.0" / "zinc"
    if sbt_zinc.is_dir():
        (agent_home / ".sbt" / "global" / "zinc").mkdir(parents=True, exist_ok=True)
        mounts.append((sbt_zinc, "/home/sandbox/.sbt/global/zinc"))

    return mounts


def build_sandbox_command(
    layout: SandboxLayout,
    inner_cmd: list[str],
    *,
    backend: str = "bwrap",
    cpus: int = 4,
    memory_gb: int = 16,
    conda_prefix: str | Path | None = None,
    proxy_port: int = 18080,
    stdin_file: str = "",
    docker_image: str = "ubuntu:22.04",
    extra_env: dict[str, str] | None = None,
    workspace_readonly: bool = False,
) -> list[str]:
    """Wrap `inner_cmd` inside a network-isolated bwrap/Docker/local execution command."""
    init_script = container_init_script_path()
    bridge_prefix = [
        "python3",
        "/run/cfugym/init.py" if backend != "local" else str(init_script),
        "--bridge",
        "--listen-port",
        str(int(proxy_port)),
        "--llm-sock",
        "/run/cfugym/llm.sock" if backend != "local" else str(layout.llm_sock),
        "--submit-sock",
        "/run/cfugym/submit.sock" if backend != "local" else str(layout.submit_sock),
    ]
    if stdin_file:
        bridge_prefix.extend(["--stdin-file", stdin_file])
    wrapped = [*bridge_prefix, "--", *inner_cmd]

    if backend == "local":
        return wrapped

    if backend == "bwrap":
        argv: list[str] = [
            "bwrap",
            "--clearenv",
            "--unshare-net",
            "--unshare-pid",
            "--die-with-parent",
            "--proc", "/proc",
            "--dev", "/dev",
        ]
        for sys_dir in ("/usr", "/bin", "/lib", "/lib64", "/sbin", "/etc"):
            if Path(sys_dir).exists():
                argv.extend(["--ro-bind", sys_dir, sys_dir])
        if conda_prefix and Path(conda_prefix).is_dir():
            prefix_str = str(Path(conda_prefix).resolve())
            argv.extend(["--ro-bind", prefix_str, prefix_str])
        for tool_dir in _toolchain_ro_dirs():
            argv.extend(["--ro-bind", str(tool_dir), str(tool_dir)])

        argv.extend([
            "--bind", str(layout.tmp_dir), "/tmp",
            "--ro-bind", str(layout.repo_dir), layout.container_repo,
            "--ro-bind" if workspace_readonly else "--bind",
            str(layout.workspace_dir), layout.container_workspace,
            "--bind", str(layout.sockets_dir), "/run/cfugym",
            # Bind /home/sandbox BEFORE nested cache --ro-binds so caches stay visible.
            "--bind", str(layout.agent_home), "/home/sandbox",
            "--ro-bind", str(init_script), "/run/cfugym/init.py",
        ])
        for host_cache, container_cache in _sbt_cache_mounts(layout.agent_home):
            argv.extend(["--ro-bind", str(host_cache), container_cache])
        if layout.bin_dir is not None and layout.bin_dir.is_dir():
            argv.extend(["--ro-bind", str(layout.bin_dir), "/opt/cfugym/bin"])
        if layout.target_dir is not None and layout.target_dir.is_dir():
            argv.extend(["--bind", str(layout.target_dir), f"{layout.container_repo}/target"])
        argv.extend(["--chdir", layout.container_repo])
        for key, value in sorted((extra_env or {}).items()):
            argv.extend(["--setenv", str(key), str(value)])
        argv.extend(wrapped)
        return argv

    if backend == "docker":
        argv = [
            "docker", "run", "--rm",
            "--network", "none",
            "--cpus", str(max(1, int(cpus))),
            "--memory", f"{max(1, int(memory_gb))}g",
            "-w", layout.container_repo,
            "-v", f"{layout.repo_dir}:{layout.container_repo}:ro",
            "-v", f"{layout.workspace_dir}:{layout.container_workspace}:{'ro' if workspace_readonly else 'rw'}",
            "-v", f"{layout.sockets_dir}:/run/cfugym:rw",
            "-v", f"{layout.agent_home}:/home/sandbox:rw",
            "-v", f"{layout.tmp_dir}:/tmp:rw",
            "-v", f"{init_script}:/run/cfugym/init.py:ro",
        ]
        if layout.bin_dir is not None and layout.bin_dir.is_dir():
            argv.extend(["-v", f"{layout.bin_dir}:/opt/cfugym/bin:ro"])
        if conda_prefix and Path(conda_prefix).is_dir():
            prefix_str = str(Path(conda_prefix).resolve())
            argv.extend(["-v", f"{prefix_str}:{prefix_str}:ro"])
        for tool_dir in _toolchain_ro_dirs():
            argv.extend(["-v", f"{tool_dir}:{tool_dir}:ro"])
        for host_cache, container_cache in _sbt_cache_mounts(layout.agent_home):
            argv.extend(["-v", f"{host_cache}:{container_cache}:ro"])
        if layout.target_dir is not None and layout.target_dir.is_dir():
            argv.extend(["-v", f"{layout.target_dir}:{layout.container_repo}/target:rw"])
        for key, value in sorted((extra_env or {}).items()):
            argv.extend(["-e", f"{key}={value}"])
        argv.append(docker_image)
        argv.extend(wrapped)
        return argv

    raise ValueError(f"unsupported sandbox backend: {backend!r}")
