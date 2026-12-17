#!/usr/bin/env python3
"""Zone B grading worker: compile, simulate and observe inside an isolated image.

This file is mounted read-only at /opt/cfubench-grade and runs inside the same
immutable toolchain image as Zone A. It imports only the Python standard
library. It produces raw observations; the host judge owns every verdict.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time


PLATFORM = Path(os.environ.get("CFUBENCH_PLATFORM", "/platform/repo"))
INPUT = Path(os.environ.get("CFUBENCH_GRADE_INPUT", "/grade/input"))
OUT = Path(os.environ.get("CFUBENCH_GRADE_OUT", "/grade/out"))
SCRATCH = Path(os.environ.get("CFUBENCH_SCRATCH", "/scratch"))
HOME = Path(os.environ.get("HOME", "/home/agent"))

MAX_TAIL_BYTES = 256 * 1024
MAX_FULL_LOG_BYTES = 32 * 1024 * 1024
STEP_NAMES = (
    "reference_sw", "reference_sim", "amaranth_emit", "soc_gen",
    "cfu_sw", "cfu_sim", "gen_agent_cfu", "yosys",
)

VERIFY_RE = re.compile(
    r"EMBENCH_VERIFY_(?P<status>PASS|FAIL)\s+"
    r"benchmark=(?P<benchmark>\S+)\s+"
    r"verify=(?P<verify>-?\d+)\s+result=(?P<result>-?\d+)"
)
PROFILE_RE = re.compile(r"^[ \t]*(?:\[info\][ \t]+)?CFU_AGENT_PROFILE[ \t]+(?P<body>[^\n]*)",
                        re.MULTILINE)
STATUS_RE = re.compile(
    r"EMBENCH_CFU_STATUS\s+benchmark=(\S+)\s+flags=(\d+)\s+protocol=(\S+)"
)


def _writable_tree(path):
    path = Path(path)
    if not path.exists():
        return
    items = [path]
    for base, dirs, files in os.walk(path):
        items.extend(Path(base) / name for name in dirs)
        items.extend(Path(base) / name for name in files)
    for item in items:
        mode = stat.S_IMODE(os.lstat(item).st_mode)
        os.chmod(item, mode | stat.S_IWUSR)


def seed_caches(home_dir=HOME):
    source = Path("/opt/toolchains/cache")
    home_dir = Path(home_dir)
    if not source.is_dir():
        return
    home_dir.mkdir(parents=True, exist_ok=True)
    for name, target in (("sbt", home_dir / ".sbt"), ("coursier", home_dir / ".cache/coursier"),
                         ("ivy2", home_dir / ".ivy2")):
        src = source / name
        if not src.is_dir() or (target / ".seeded").exists():
            continue
        target.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, target, dirs_exist_ok=True)
        _writable_tree(target)
        (target / ".seeded").write_text("seeded\n", encoding="utf-8")
    os.environ.setdefault("SBT_OPTS",
                          f"-Dsbt.boot.directory={home_dir}/.sbt/boot -Dsbt.ivy.home={home_dir}/.ivy2")
    os.environ.setdefault("COURSIER_CACHE", str(home_dir / ".cache/coursier"))


def prepare_repo(platform_dir=PLATFORM, scratch_dir=SCRATCH):
    platform_dir, scratch_dir = Path(platform_dir), Path(scratch_dir)
    repo = scratch_dir / "repo"
    if (repo / "build.sbt").is_file():
        _writable_tree(repo)
        return repo
    if repo.exists():
        _writable_tree(repo)
        shutil.rmtree(repo)
    shutil.copytree(platform_dir, repo, symlinks=True)
    _writable_tree(repo)
    return repo


def _copy_tree(source, target):
    source, target = Path(source), Path(target)
    if not source.is_dir():
        raise ValueError(f"missing grade input directory: {source}")
    if target.exists():
        _writable_tree(target)
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target, symlinks=False)
    _writable_tree(target)


def parse_verify(text):
    matches = list(VERIFY_RE.finditer(text or ""))
    if not matches:
        return None
    match = matches[-1]
    return {"benchmark": match.group("benchmark"), "pass": match.group("status") == "PASS",
            "verify": int(match.group("verify")), "result": int(match.group("result"))}


def parse_cycles(text, task):
    value = None
    for match in PROFILE_RE.finditer(text or ""):
        for token in match.group("body").split():
            if "=" not in token:
                continue
            key, raw = token.split("=", 1)
            if key == task:
                try:
                    value = int(raw)
                except ValueError:
                    pass
    return value


def parse_cfu_status(text):
    matches = list(STATUS_RE.finditer(text or ""))
    if not matches:
        return None
    records = []
    for match in matches:
        flags = int(match.group(2))
        records.append({"benchmark": match.group(1), "flags": flags,
                        "protocol": match.group(3), "ok":
                        flags == 0 and match.group(3) == "sticky_csr_801_v1"})
    result = dict(records[-1])
    result["ok"] = all(record["ok"] for record in records)
    if len(records) > 1:
        result["records"] = records
    return result


def parse_output(text, task):
    return {"stdout_tail": text,
            "profile_cycles": parse_cycles(text, task),
            "verify_line": parse_verify(text),
            "cfu_status": parse_cfu_status(text)}


def _run_step(name, argv, *, cwd, timeout, out_dir, scratch_dir, env):
    logs = Path(out_dir) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    full_logs = Path(scratch_dir) / "logs"
    full_logs.mkdir(parents=True, exist_ok=True)
    full_path = full_logs / f"{name}.log"
    start = time.monotonic()
    tail = bytearray()
    total = 0
    truncated = False
    timed_out = False
    code = None
    try:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                start_new_session=True)
    except OSError as exc:
        message = f"failed to start {argv[0]}: {exc}\n".encode("utf-8", "replace")
        (full_logs / f"{name}.log").write_bytes(message)
        return {"status": "failed", "returncode": None, "timed_out": False,
                "elapsed_ms": 0, "log_relpath": f"logs/{name}.log",
                "log_truncated": False}, message.decode("utf-8", "replace")

    def drain():
        nonlocal total, truncated
        with full_path.open("wb") as full:
            while True:
                chunk = proc.stdout.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total <= MAX_FULL_LOG_BYTES:
                    full.write(chunk)
                else:
                    truncated = True
                tail.extend(chunk)
                if len(tail) > MAX_TAIL_BYTES:
                    del tail[:-MAX_TAIL_BYTES]

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
    else:
        # Clean up any daemonized children left behind by a completed step.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    reader.join(timeout=10)
    if proc.stdout:
        proc.stdout.close()
    code = proc.returncode
    elapsed = round((time.monotonic() - start) * 1000)
    status = "timeout" if timed_out else ("ok" if code == 0 else "failed")
    bounded = bytes(tail)
    if total > MAX_TAIL_BYTES:
        truncated = True
    return {"status": status, "returncode": code, "timed_out": timed_out,
            "elapsed_ms": elapsed, "log_relpath": f"logs/{name}.log",
            "log_truncated": truncated}, bounded.decode("utf-8", "replace")


def _overlay_settings(job, design_rel):
    settings = []
    if job["hw_lang"] == "spinal":
        settings += [
            f'set Compile/unmanagedSourceDirectories += (Compile/baseDirectory).value / "{design_rel}"',
            'set Compile/unmanagedSources := AgentCfuSourceFilter.sources((Compile/unmanagedSourceDirectories).value)',
        ]
    return settings


def software_command(job, cfg_rel, config):
    cfg_rel = Path(cfg_rel).as_posix()
    rel = os.path.relpath(cfg_rel, "sw")
    sources = [f"{rel}/src/*.c", f"{rel}/support/beebsc.c", f"{rel}/board/boardsupport.c"]
    sources += [f"{rel}/support/{name}" for name in job.get("extra_support_c", [])]
    includes = f"{rel}/support {rel}/board {rel}/include"
    flags = list(job.get("reference_cflags" if config == "reference" else "cfu_cflags",
                         job.get("c_defines", [])))
    for required in ("-mno-relax", "-DUSE_GP"):
        if required not in flags:
            flags.append(required)
    if not any(item.startswith("--specs=") for item in flags):
        if any(Path("/usr/lib/gcc/riscv64-unknown-elf").glob("*/picolibc.specs")):
            flags.append("--specs=picolibc.specs")
            # The platform Makefile passes its linker script through -Wl,-T,
            # which picolibc.specs does not recognize; without a top-level -T
            # it also injects -Tpicolibc.ld and merges two memory maps.
            flags += ["-T", "/dev/null"]
    return [
        "make", "-C", "sw", "TARGET=vexii_soc", f"MARCH={job['march']}",
        "NO_INLINE=0", f"MAIN={rel}/embench_main", f"BUILD={rel}/build",
        f"EXTRA_SOURCES={' '.join(sources)}", f"EXTRA_INCLUDES={includes}",
        f"EXTRA_CFLAGS={' '.join(flags)}", "compile",
    ]


def _yosys_script(files, top, out_yosys):
    lines = ["# Auto-generated by cfubench Zone B grade worker"]
    for file in files:
        # Yosys 0.33 (the pinned image) does not strip quotes from script paths.
        lines.append(f"read_verilog -sv {file}")
    lines += [
        f"hierarchy -check -top {top}",
        "proc", "opt", "fsm", "opt", "memory", "opt", "techmap", "opt",
        "abc -fast", "opt", "flatten", "opt", "clean", "check",
        f"tee -o {out_yosys / 'stat.txt'} stat -top {top}",
        f"tee -o {out_yosys / 'stat.json'} stat -json -top {top}",
    ]
    return "\n".join(lines) + "\n"


def _yosys_metrics(stat_path):
    try:
        data = json.loads(Path(stat_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    modules = data.get("modules", {}) if isinstance(data, dict) else {}
    module = modules.get("\\AgentCfu") or modules.get("AgentCfu")
    if not isinstance(module, dict):
        return {}
    keys = ("num_cells", "num_wires", "num_memories", "num_memory_bits")
    return {key: module.get(key) for key in keys if key in module} | {
        "cell_counts": module.get("num_cells_by_type", {}),
    }


def _freeze_soc(soc_dir, out_dir):
    target = Path(out_dir) / "frozen_soc"
    target.mkdir(parents=True, exist_ok=True)
    files = []
    suffixes = {".v", ".sv", ".vh", ".svh", ".bin", ".mem", ".hex", ".dat"}
    for path in sorted(Path(soc_dir).rglob("*")):
        if not path.is_file() or path.is_symlink() or path.suffix.lower() not in suffixes:
            continue
        rel = path.relative_to(soc_dir).as_posix()
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        files.append({"path": rel, "size": dest.stat().st_size,
                      "sha256": "sha256:" + hashlib.sha256(dest.read_bytes()).hexdigest()})
    return {"files": files}


def run_worker(input_dir=INPUT, out_dir=OUT, platform_dir=PLATFORM,
               scratch_dir=SCRATCH, home_dir=HOME):
    input_dir, out_dir, platform_dir = Path(input_dir), Path(out_dir), Path(platform_dir)
    scratch_dir, home_dir = Path(scratch_dir), Path(home_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    seed_caches(home_dir)
    job = json.loads((input_dir / "job.json").read_text(encoding="utf-8"))
    task = job["task"]
    repo = prepare_repo(platform_dir, scratch_dir)
    workspace = Path("agents/generated/grade/workspace")
    design_rel = (workspace / "design").as_posix()
    soc_rel = (workspace / "soc").as_posix()
    cfu_rtl_rel = (workspace / "cfu_rtl").as_posix()
    ref_rel = (workspace / f"embench_{task}" / "reference").as_posix()
    cfu_rel = (workspace / f"embench_{task}" / "cfu").as_posix()
    reference_only = bool(job.get("reference_only"))
    _copy_tree(input_dir / "reference", repo / ref_rel)
    if not reference_only:
        _copy_tree(input_dir / "design", repo / design_rel)
        _copy_tree(input_dir / "cfu", repo / cfu_rel)
    for rel in (ref_rel,) if reference_only else (ref_rel, cfu_rel):
        (repo / rel / "include").mkdir(parents=True, exist_ok=True)
    (repo / soc_rel).mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("HOME", str(home_dir))
    env.setdefault("SBT_OPTS",
                   f"-Dsbt.boot.directory={home_dir}/.sbt/boot -Dsbt.ivy.home={home_dir}/.ivy2")
    env.setdefault("COURSIER_CACHE", str(home_dir / ".cache/coursier"))
    timeouts = job.get("step_timeouts", {})
    steps = {}
    log_tails = {}
    observations = {
        "schema": "grade-observations/1",
        "task": task,
        "hw_lang": job["hw_lang"],
        "cost_backend": job["cost_backend"],
        "target_frequency_mhz": job["target_frequency_mhz"],
        "verifier_isolation": "in_process",
        "steps": steps,
    }

    def step(name, argv, *, cwd=repo, timeout=None, run_env=None):
        result, text = _run_step(name, argv, cwd=cwd, timeout=timeout or timeouts.get(name, 1800),
                                 out_dir=out_dir, scratch_dir=scratch_dir, env=run_env or env)
        steps[name] = result
        log_tails[name] = text
        return result["status"] == "ok", text

    def finish():
        for name in STEP_NAMES:
            if name == "amaranth_emit" and job["hw_lang"] != "amaranth":
                continue
            steps.setdefault(name, {"status": "skipped", "returncode": None,
                                    "timed_out": False, "elapsed_ms": 0,
                                    "log_relpath": "", "log_truncated": False})
        for name, text in log_tails.items():
            (out_dir / "logs" / f"{name}.log").write_text(text, encoding="utf-8", errors="replace")
        (out_dir / "observations.json").write_text(
            json.dumps(observations, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return observations

    gen_flags = list(job.get("gen_flags", []))
    datapath_flags = list(job.get("datapath_flags", []))
    verilog_path = str((repo / design_rel / "AgentCfuVerilog.v").resolve())
    verilog_arg = verilog_path if job["hw_lang"] in ("verilog", "amaranth") else None
    ref_elf = str((repo / ref_rel / "embench_main.elf").resolve())
    cfu_elf = str((repo / cfu_rel / "embench_main.elf").resolve())

    try:
        ok, text = step("reference_sw", software_command(job, ref_rel, "reference"),
                        timeout=timeouts.get("reference_sw", 1800))
        if not ok:
            return finish()
        ok, text = step("reference_sim", ["sbt", "-batch",
                        "runMain vexiiriscv.soc.mico.MiCoSocSim --load-elf "
                        + ref_elf + " " + " ".join(gen_flags)],
                        timeout=timeouts.get("reference_sim", 1800),
                        run_env={**env, "SPINALSIM_WORKSPACE":
                                 str(scratch_dir / "sim_reference")})
        observations["reference"] = parse_output(text, task)
        if not ok:
            return finish()
        if reference_only:
            return finish()
        # The remaining steps execute untrusted candidate Scala/Python. Never
        # leave reference results or logs readable by that code.
        for name in ("reference_sw", "reference_sim"):
            for suffix in (".log",):
                try:
                    (scratch_dir / "logs" / f"{name}{suffix}").unlink()
                except FileNotFoundError:
                    pass
        shutil.rmtree(repo / ref_rel, ignore_errors=True)

        if job["hw_lang"] == "amaranth":
            emitter = platform_dir / "src/main/python/amaranth_cfu/emit_agent_cfu_amaranth.py"
            ok, _ = step("amaranth_emit", [
                sys.executable, str(emitter),
                "--src", str((repo / design_rel / "AgentCfuAmaranth.py").resolve()),
                "--out", verilog_path,
            ], timeout=timeouts.get("amaranth_emit", 300))
            if not ok:
                return finish()

        ok, _ = step("soc_gen", ["sbt", "-batch",
                    *_overlay_settings(job, design_rel),
                    f'set run / baseDirectory := (Compile/baseDirectory).value / "{soc_rel}"',
                    "runMain vexiiriscv.soc.mico.MiCoSocGen "
                    + " ".join(gen_flags)
                    + (f" --agent-cfu-verilog {verilog_arg}" if verilog_arg else "")],
                    timeout=timeouts.get("soc_gen", 1800))
        if not ok:
            return finish()
        if job.get("export_soc_rtl"):
            observations["frozen_soc"] = _freeze_soc(repo / soc_rel, out_dir)
        # Restore the host-admitted candidate harness after any candidate
        # generator code ran in this single-container worker.
        _copy_tree(input_dir / "cfu", repo / cfu_rel)

        ok, _ = step("cfu_sw", software_command(job, cfu_rel, "cfu"),
                     timeout=timeouts.get("cfu_sw", 1800))
        if not ok:
            return finish()
        ok, text = step("cfu_sim", ["sbt", "-batch",
                        *_overlay_settings(job, design_rel),
                        "runMain vexiiriscv.soc.mico.MiCoSocSim --load-elf "
                        + cfu_elf + " " + " ".join(gen_flags)
                        + (f" --agent-cfu-verilog {verilog_arg}" if verilog_arg else "")],
                        timeout=timeouts.get("cfu_sim", 1800),
                        run_env={**env, "SPINALSIM_WORKSPACE":
                                 str(scratch_dir / "sim_cfu")})
        observations["cfu"] = parse_output(text, task)
        if ok:
            rtl_dir = repo / cfu_rtl_rel
            rtl_dir.mkdir(parents=True, exist_ok=True)
            ok, _ = step("gen_agent_cfu", ["sbt", "-batch",
                        *_overlay_settings(job, design_rel),
                        "runMain vexiiriscv.soc.mico.GenAgentCfu --out-dir "
                        + str(rtl_dir.resolve()) + " "
                        + " ".join(datapath_flags)
                        + (f" --agent-cfu-verilog {verilog_arg}" if verilog_arg else "")],
                        timeout=timeouts.get("gen_agent_cfu", 1800))
            if ok:
                files = sorted(p for p in rtl_dir.rglob("*")
                               if p.is_file() and p.suffix in {".v", ".sv", ".vh", ".svh"})
                if not files:
                    return finish()
                yosys_out = out_dir / "yosys"
                yosys_out.mkdir(parents=True, exist_ok=True)
                script_path = scratch_dir / "yosys.ys"
                script_path.write_text(_yosys_script(files, "AgentCfu", yosys_out),
                                       encoding="utf-8")
                ok, _ = step("yosys", ["yosys", "-s", str(script_path)],
                             timeout=timeouts.get("yosys", 1800))
                observations["yosys"] = {
                    "top": "AgentCfu",
                    "stat_text_relpath": "yosys/stat.txt",
                    "stat_json_relpath": "yosys/stat.json",
                    **_yosys_metrics(yosys_out / "stat.json"),
                }
        return finish()
    except Exception as exc:  # noqa: BLE001 - preserve a machine-readable failure
        observations["worker_error"] = f"{type(exc).__name__}: {exc}"
        return finish()


def main(argv=None):
    try:
        run_worker()
    except Exception as exc:  # noqa: BLE001
        print(f"grade worker failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
