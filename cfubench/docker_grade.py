"""Host-side Zone B grading orchestration and Zone J independent verdict."""

import json
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
from uuid import uuid4

from agents.cfu_design_agent.benchmark import embench as agent_embench, embench_patchers
from agents.cfu_design_agent.flow import gates
from agents.cfu_design_agent.runtime import commands as agent_commands, resource_slots, vivado

from . import embench, grading, opencode, platform_snapshot, runs


WORKER_DIR = Path(__file__).resolve().parent / "worker"
WORKER_MOUNT = "/opt/cfubench-grade"
GRADE_INPUT = "/grade/input"
GRADE_OUT = "/grade/out"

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


def _parse_verify(text):
    matches = list(VERIFY_RE.finditer(text or ""))
    if not matches:
        return None
    match = matches[-1]
    return {"benchmark": match.group("benchmark"), "pass": match.group("status") == "PASS",
            "verify": int(match.group("verify")), "result": int(match.group("result"))}


def _parse_cycles(text, task):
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


def _parse_status(text):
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


def _open_output(out_dir, rel):
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel:
        raise ValueError("unsafe grade output path")
    parts = Path(rel).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError("unsafe grade output path")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_DIRECTORY", 0)
    directory = os.open(out_dir, flags | getattr(os, "O_CLOEXEC", 0))
    try:
        for part in parts[:-1]:
            child = os.open(part, flags | getattr(os, "O_CLOEXEC", 0), dir_fd=directory)
            os.close(directory)
            directory = child
        return os.open(parts[-1], os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                       | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0),
                       dir_fd=directory)
    finally:
        os.close(directory)


def read_output_text(out_dir, rel, max_bytes=4 * 1024 * 1024):
    return read_output_bytes(out_dir, rel, max_bytes).decode("utf-8", "replace")


def read_output_bytes(out_dir, rel, max_bytes=4 * 1024 * 1024):
    fd = _open_output(out_dir, rel)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_size > max_bytes):
            raise ValueError(f"unsupported or oversized grade output: {rel}")
        data = bytearray()
        while len(data) <= max_bytes:
            chunk = os.read(fd, min(65536, max_bytes + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
    finally:
        os.close(fd)
    if len(data) > max_bytes:
        raise ValueError(f"grade output is too large: {rel}")
    return bytes(data)


def _build_job(task, state, sources=None):
    project = state.get("benchmark_project") or {}
    spec = state.get("isa_spec") or {}
    timeout = max(1, int(task.eda_timeout))
    design_files = []
    for rel in sorted((sources or {}).keys()):
        if rel.startswith("design/") and rel[len("design/"):]:
            name = rel[len("design/"):]
            if "/" not in name and "\\" not in name and name not in (".", ".."):
                design_files.append(name)
    return {
        "schema": "grade-input/1",
        "task": task.name,
        "hw_lang": task.hw_lang,
        "cost_backend": task.cost_backend,
        "target_frequency_mhz": task.target_frequency_mhz,
        "max_yosys_cells": task.max_yosys_cells,
        "eda_timeout": task.eda_timeout,
        "march": agent_embench.DEFAULT_MARCH,
        "verification": project.get("verification", "none"),
        "step_timeouts": {
            "reference_sw": 1800, "reference_sim": timeout,
            "amaranth_emit": 300, "soc_gen": timeout,
            "cfu_sw": 1800, "cfu_sim": timeout,
            "gen_agent_cfu": timeout, "yosys": timeout,
        },
        "gen_flags": agent_commands.agent_cfu_gen_flags(spec, task.target_frequency_mhz),
        "datapath_flags": agent_commands.agent_cfu_datapath_flags(spec),
        "reference_cflags": agent_embench.config_cflags(task.name, "reference"),
        "cfu_cflags": agent_embench.config_cflags(task.name, "cfu"),
        "c_defines": agent_embench.config_defines(task.name, "reference"),
        "expected_design_files": design_files,
        "extra_support_c": [name for name in embench_patchers.extra_support_files(task.name)
                            if name.endswith(".c")],
        "export_soc_rtl": task.cost_backend == "vivado",
    }


def _build_input(input_dir, state, task, sources):
    input_dir = Path(input_dir)
    root = Path(grading.ROOT)
    workspace = root / state["run_root"] / "workspace" / f"embench_{task.name}"
    for config in ("reference", "cfu"):
        shutil.copytree(workspace / config, input_dir / config)
    design_dir = input_dir / "design"
    design_dir.mkdir()
    for rel, text in sorted(sources.items()):
        if not rel.startswith("design/"):
            continue
        name = rel[len("design/"):]
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            raise ValueError(f"unsafe design path: {rel}")
        (design_dir / name).write_text(text, encoding="utf-8")
    job = _build_job(task, state, sources)
    (input_dir / "job.json").write_text(json.dumps(job, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8")
    return job


def worker_command(*, input_dir, out_dir, scratch_dir, home_dir, image, container_name):
    docker = shutil.which("docker")
    if not docker:
        raise ValueError("Docker CLI is required for grade --image")
    return [
        docker, "run", "--rm", "--name", container_name,
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", os.environ.get("CFUBENCH_DOCKER_PIDS", "1024"),
        "--memory", os.environ.get("CFUBENCH_DOCKER_MEMORY", "12g"),
        "--cpus", os.environ.get("CFUBENCH_DOCKER_CPUS", "8"),
        "--network", "none",
        "--tmpfs", "/tmp:rw,exec,size=1g",
        "--workdir", "/scratch",
        "--mount", f"type=bind,source={Path(input_dir).resolve()},target={GRADE_INPUT},readonly",
        "--mount", f"type=bind,source={WORKER_DIR},target={WORKER_MOUNT},readonly",
        "--mount", f"type=bind,source={Path(out_dir).resolve()},target={GRADE_OUT}",
        "--mount", f"type=bind,source={Path(scratch_dir).resolve()},target=/scratch",
        "--mount", f"type=bind,source={Path(home_dir).resolve()},target=/home/agent",
        "--env", "LANG=C.UTF-8",
        image, "/usr/bin/python3", f"{WORKER_MOUNT}/grade_worker.py",
    ]


def _step_failed(steps, name):
    step = steps.get(name)
    return not isinstance(step, dict) or step.get("status") != "ok"


def _gate_reference(task, observations, steps):
    ref = observations.get("reference")
    if not isinstance(ref, dict):
        ref = {}
    text = ref.get("stdout_tail") if isinstance(ref.get("stdout_tail"), str) else ""
    verify = _parse_verify(text)
    cycles = _parse_cycles(text, task.name)
    gate = {"ok": False, "verify_line": verify, "cycles": cycles}
    failed_step = next(
        (name for name in ("reference_sw", "reference_sim") if _step_failed(steps, name)),
        None,
    )
    if failed_step is not None:
        step = steps.get(failed_step) if isinstance(steps.get(failed_step), dict) else {}
        timed_out = step.get("timed_out") is True
        gate["reason"] = f"{failed_step}_{'timeout' if timed_out else 'failed'}"
        gate["failed_step"] = failed_step
        gate["steps"] = {
            name: {
                key: step.get(key)
                for key in ("status", "returncode", "timed_out", "elapsed_ms")
            }
            for name in ("reference_sw", "reference_sim")
            if isinstance((step := steps.get(name)), dict)
        }
        return gate, False
    if not verify or not verify["pass"] or verify["verify"] != 1 or verify["benchmark"] != task.name:
        gate["reason"] = "reference_invalid"
        return gate, False
    if not isinstance(cycles, int) or cycles <= 0:
        gate["reason"] = "reference_invalid"
        return gate, False
    gate["ok"] = True
    return gate, True


def _persist_grade_logs(root, evaluation, out_dir, base_dir, observations, report):
    """Keep bounded private failure evidence after the temp grade dir is gone."""
    destination = Path(root) / "grade_logs" / evaluation
    try:
        destination.mkdir(mode=0o700, parents=True, exist_ok=True)
        logs_dir = destination / "logs"
        logs_dir.mkdir(mode=0o700, exist_ok=True)
        copied = []
        if isinstance(observations, dict):
            try:
                data = read_output_bytes(out_dir, "observations.json",
                                         max_bytes=4 * 1024 * 1024)
                (destination / "observations.json").write_bytes(data)
                copied.append("observations.json")
            except (OSError, ValueError):
                pass
            steps = observations.get("steps") if isinstance(observations.get("steps"), dict) else {}
            for name, step in steps.items():
                if not isinstance(step, dict) or not isinstance(step.get("log_relpath"), str):
                    continue
                relpath = step["log_relpath"]
                if not re.fullmatch(r"logs/[A-Za-z0-9_.-]+", relpath):
                    continue
                try:
                    text = read_output_text(out_dir, relpath, max_bytes=256 * 1024)
                except (OSError, ValueError):
                    continue
                filename = Path(relpath).name
                (logs_dir / filename).write_text(text, encoding="utf-8")
                copied.append(f"logs/{filename}")
        if (out_dir / "logs").is_dir():
            for path in sorted((out_dir / "logs").glob("*.log")):
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", path.name):
                    continue
                try:
                    text = read_output_text(
                        out_dir, f"logs/{path.name}", max_bytes=256 * 1024
                    )
                except (OSError, ValueError):
                    continue
                (logs_dir / path.name).write_text(text, encoding="utf-8")
                copied.append(f"logs/{path.name}")
        for name in ("worker.stdout", "worker.stderr"):
            source = Path(base_dir) / name
            if source.is_file():
                (destination / name).write_text(
                    _bounded_host_tail(source, max_bytes=8192), encoding="utf-8"
                )
                copied.append(name)
        report["grade_logs"] = str(destination)
        if isinstance(observations, dict):
            reference = observations.get("reference")
            text = reference.get("stdout_tail") if isinstance(reference, dict) else None
            if isinstance(text, str) and text:
                report["reference_log_tail"] = text[-8192:]
        if copied:
            report["grade_log_files"] = copied
    except OSError:
        pass
    return report


def _judge_yosys(task, job, out_dir, steps):
    if _step_failed(steps, "gen_agent_cfu") or _step_failed(steps, "yosys"):
        return {"ok": False, "reason": "yosys_failed", "backend": "yosys"}
    try:
        data = json.loads(read_output_text(out_dir, "yosys/stat.json", max_bytes=16 * 1024 * 1024))
        modules = data.get("modules", {}) if isinstance(data, dict) else {}
        if not isinstance(modules, dict):
            return {"ok": False, "reason": "yosys_stat_invalid", "backend": "yosys"}
        module = modules.get("\\AgentCfu") or modules.get("AgentCfu")
        cells = module.get("num_cells") if isinstance(module, dict) else None
    except (OSError, ValueError):
        return {"ok": False, "reason": "yosys_stat_invalid", "backend": "yosys"}
    if not isinstance(cells, int) or isinstance(cells, bool) or cells < 0:
        return {"ok": False, "reason": "yosys_stat_invalid", "backend": "yosys"}
    gate = {"ok": cells <= task.max_yosys_cells, "backend": "yosys",
            "num_cells": cells, "max_yosys_cells": task.max_yosys_cells}
    if not gate["ok"]:
        gate["reason"] = "yosys_cell_budget"
    return gate


def _stage_frozen_soc(out_dir, observations, run_dir):
    frozen = observations.get("frozen_soc")
    if not isinstance(frozen, dict):
        frozen = {}
    entries = frozen.get("files") if isinstance(frozen, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("Vivado requires a nonempty frozen_soc fileset")
    rtl_root = Path(run_dir) / "rtl"
    if rtl_root.exists():
        shutil.rmtree(rtl_root)
    rtl_root.mkdir(parents=True, exist_ok=True)
    snapshot = []
    seen = set()
    total = 0
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("invalid frozen_soc entry")
        rel = entry.get("path")
        digest = str(entry.get("sha256", ""))
        size = entry.get("size")
        if digest.startswith("sha256:"):
            digest = digest[len("sha256:"):]
        if (not isinstance(rel, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or not isinstance(size, int) or isinstance(size, bool) or size < 0):
            raise ValueError("invalid frozen_soc entry")
        if rel in seen:
            raise ValueError(f"duplicate frozen_soc file: {rel}")
        seen.add(rel)
        parts = Path(rel).parts
        if not parts or Path(rel).is_absolute() or any(part in ("", ".", "..") for part in parts):
            raise ValueError(f"unsafe frozen_soc path: {rel}")
        data = read_output_bytes(out_dir, f"frozen_soc/{rel}", max_bytes=64 * 1024 * 1024)
        total += len(data)
        if total > 256 * 1024 * 1024 or len(data) != size:
            raise ValueError(f"frozen_soc size mismatch: {rel}")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"frozen_soc hash mismatch: {rel}")
        destination = rtl_root / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        snapshot.append({"path": Path(rel).as_posix(), "sha256": digest})
    files = sorted(path for path in rtl_root.rglob("*")
                   if path.is_file() and not path.is_symlink())
    if len(files) != len(snapshot):
        raise ValueError("frozen_soc contains unexpected files")
    return rtl_root, files, snapshot


def _judge_vivado(task, out_dir, observations, run_dir, *, runner=None):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "vivado_out"
    try:
        rtl_root, files, snapshot = _stage_frozen_soc(out_dir, observations, run_dir)
        cfg = vivado.validate_inputs(
            run_dir, rtl_root, files, out, part=task.fpga_part,
            target_frequency_mhz=task.target_frequency_mhz,
            threads=task.vivado_threads,
        )
        host_root = Path(grading.ROOT).resolve()
        host_state = {
            "workdir": str(host_root),
            "run_root": run_dir.resolve().relative_to(host_root).as_posix(),
            "rtl_snapshot": {"files": snapshot},
            "fpga_part": cfg["part"],
            "target_frequency_mhz": cfg["target_frequency_mhz"],
            "vivado_threads": cfg["threads"],
            "eda_timeout": task.eda_timeout,
        }
        argv = vivado.build_command(host_state, rtl_root, out)
    except (OSError, ValueError, RuntimeError) as exc:
        return {"ok": False, "backend": "vivado", "reason": "frozen_soc_invalid",
                "error": str(exc)}
    timeout = int(task.eda_timeout) + 30
    if runner is not None:
        try:
            code = runner(argv)
        except (OSError, subprocess.SubprocessError) as exc:
            return {"ok": False, "backend": "vivado", "reason": "vivado_failed",
                    "error": str(exc)}
    else:
        timing = {}
        log_path = run_dir / "vivado.log"
        try:
            with resource_slots.acquire(host_root, "vivado", timeout,
                                        resource_slots.vivado_slots(), timing):
                with log_path.open("wb") as log:
                    proc = subprocess.run(
                        argv, cwd=host_root, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, timeout=timeout,
                    )
                code = proc.returncode
        except subprocess.TimeoutExpired as exc:
            if getattr(exc, "phase", "") == "vivado_slot_wait":
                return {"ok": False, "backend": "vivado",
                        "reason": "vivado_slot_wait", "infra_error": True,
                        "error": str(exc)}
            return {"ok": False, "backend": "vivado", "reason": "vivado_failed",
                    "error": str(exc)}
        except (OSError, subprocess.SubprocessError) as exc:
            return {"ok": False, "backend": "vivado", "reason": "vivado_failed",
                    "error": str(exc)}
    summary_error = ""
    summary = None
    try:
        summary = vivado.load_summary(host_root, out)
    except (OSError, ValueError) as exc:
        summary_error = str(exc)
    if summary is None:
        return {"ok": False, "backend": "vivado",
                "reason": "vivado_summary_invalid" if code == 0 else "vivado_failed",
                "returncode": code, "error": summary_error}
    gate = {"ok": summary.get("status") == "passed" and code == 0, "backend": "vivado",
            "ppa": summary}
    if not gate["ok"]:
        gate["reason"] = "fpga_ppa" if summary.get("status") != "passed" else "vivado_failed"
        if code != 0:
            gate["returncode"] = code
    return gate


def judge(task, job, out_dir, observations=None, *, host_run_dir=None, vivado_runner=None):
    if observations is None:
        observations = json.loads(read_output_text(out_dir, "observations.json", max_bytes=4 * 1024 * 1024))
    if not isinstance(observations, dict) or observations.get("schema") != "grade-observations/1":
        return {"status": "infra_error", "reason": "invalid_grade_observations"}
    if (observations.get("task") != task.name
            or observations.get("hw_lang") != job.get("hw_lang")):
        return {"status": "infra_error", "reason": "grade_observations_identity_mismatch"}
    steps = observations.get("steps")
    if not isinstance(steps, dict):
        return {"status": "infra_error", "reason": "invalid_grade_observations"}
    reference_gate, reference_ok = _gate_reference(task, observations, steps)
    if not reference_ok:
        return {"status": "infra_error", "stage": "reference", "reason": reference_gate["reason"],
                "gates": {"reference": reference_gate}}
    for name, stage in (("amaranth_emit", "hw_build"), ("soc_gen", "hw_build"),
                        ("cfu_sw", "sw_build"), ("cfu_sim", "sim")):
        if name == "amaranth_emit" and job["hw_lang"] != "amaranth":
            continue
        if _step_failed(steps, name):
            return {"status": "failed", "stage": stage, "reason": f"{name}_failed",
                    "gates": {"reference": reference_gate, "sim": {"ok": False}}}

    cfu_observation = observations.get("cfu")
    if not isinstance(cfu_observation, dict):
        cfu_observation = {}
    cfu_text = cfu_observation.get("stdout_tail")
    if not isinstance(cfu_text, str):
        cfu_text = ""
    cfu_verify = _parse_verify(cfu_text)
    cfu_cycles = _parse_cycles(cfu_text, task.name)
    cfu_status = _parse_status(cfu_text)
    reference = observations.get("reference")
    if not isinstance(reference, dict):
        reference = {}
    reference_text = reference.get("stdout_tail")
    if not isinstance(reference_text, str):
        reference_text = ""
    ref_cycles = _parse_cycles(reference_text, task.name)
    ref_verify = _parse_verify(reference_text)
    correctness_ok = True
    reason = ""
    terminal = ""
    status_records = (cfu_status.get("records") or [cfu_status]) if cfu_status else []
    status_records = [record for record in status_records
                      if isinstance(record, dict) and record.get("benchmark") == task.name]
    status_summary = dict(status_records[-1]) if status_records else cfu_status
    if status_summary is not None:
        status_summary["ok"] = bool(status_records) and all(
            record.get("ok") is True for record in status_records
        )
        if len(status_records) > 1:
            status_summary["records"] = status_records
    if cfu_verify is None:
        correctness_ok, reason, terminal = False, "result_missing", "result_missing"
    elif not cfu_verify["pass"] or cfu_verify["verify"] != 1:
        correctness_ok, reason, terminal = False, "verify_failed", "verify_failed"
    elif cfu_verify["benchmark"] != task.name:
        correctness_ok, reason, terminal = False, "verify_failed", "verify_failed"
    elif ref_verify is None or cfu_verify["result"] != ref_verify["result"]:
        correctness_ok, reason, terminal = False, "result_mismatch", "result_mismatch"
    elif not status_records:
        correctness_ok, reason, terminal = False, "cfu_status_missing", "cfu_status_missing"
    elif any(record.get("ok") is not True for record in status_records):
        correctness_ok, reason, terminal = False, "cfu_execution_error", "cfu_execution_error"
    elif not isinstance(cfu_cycles, int) or cfu_cycles <= 0 or not isinstance(ref_cycles, int) or ref_cycles <= 0:
        correctness_ok, reason, terminal = False, "no_timing", "no_timing"
    speedup = None
    below_floor = False
    if correctness_ok:
        speedup = ref_cycles * 100 // cfu_cycles
        if speedup < gates.MIN_EMBENCH_SPEEDUP_X100:
            below_floor = True
            terminal = "speedup_floor"
    sim_gate = {
        "ok": correctness_ok and not below_floor,
        "terminal_reason": terminal,
        "correctness_ok": correctness_ok,
        "timing_ok": isinstance(ref_cycles, int) and ref_cycles > 0
                     and isinstance(cfu_cycles, int) and cfu_cycles > 0,
        "performance_valid": correctness_ok,
        "reference_cycles": ref_cycles,
        "cfu_cycles": cfu_cycles,
        "speedup_x100": speedup,
        "reference_result": ref_verify.get("result") if ref_verify else None,
        "cfu_result": cfu_verify.get("result") if cfu_verify else None,
        "cfu_execution": status_summary,
    }
    if reason:
        sim_gate["reason"] = reason
    if not correctness_ok:
        return {"status": "failed", "stage": "sim", "reason": reason,
                "gates": {"reference": reference_gate, "sim": sim_gate}}

    if task.cost_backend == "vivado":
        yosys_gate = _judge_yosys(task, job, out_dir, steps)
        if yosys_gate.get("ok") and host_run_dir is not None:
            cost_gate = _judge_vivado(task, out_dir, observations, host_run_dir,
                                      runner=vivado_runner)
        elif yosys_gate.get("ok"):
            cost_gate = {"ok": False, "backend": "vivado",
                         "reason": "vivado_staging_unavailable"}
        else:
            cost_gate = yosys_gate
    else:
        cost_gate = _judge_yosys(task, job, out_dir, steps)
    if task.cost_backend == "vivado" and cost_gate is not yosys_gate:
        cost_gate["yosys_precheck"] = yosys_gate
    if cost_gate.get("infra_error"):
        return {"status": "infra_error", "stage": "cost",
                "reason": cost_gate.get("reason", "infra_error"),
                "gates": {"reference": reference_gate, "sim": sim_gate, "cost": cost_gate}}
    if below_floor:
        sim_gate["reason"] = "speedup_floor"
        return {"status": "failed", "stage": "sim", "reason": "speedup_floor",
                "gates": {"reference": reference_gate, "sim": sim_gate, "cost": cost_gate}}
    if not cost_gate.get("ok"):
        return {"status": "failed", "stage": "cost",
                "reason": cost_gate.get("reason", "cost_failed"),
                "gates": {"reference": reference_gate, "sim": sim_gate, "cost": cost_gate}}
    return {"status": "passed",
            "gates": {"reference": reference_gate, "sim": sim_gate, "cost": cost_gate}}


def _base_report(task, receipt, task_record, evaluation, actual_image, allow_drift,
                 track=None):
    platform_record = dict(task_record.get("platform") or {})
    recorded_image = platform_record.get("image_digest")
    platform_record["image_digest"] = actual_image
    if recorded_image and recorded_image != actual_image:
        platform_record["recorded_image_digest"] = recorded_image
    report = {
        "evaluation_id": evaluation,
        "candidate_digest": receipt["candidate_digest"],
        "task_digest": receipt["task_digest"],
        "cost_backend": task.cost_backend,
        "hw_lang": task.hw_lang,
        "task": task.name,
        "trust": "local-development" if allow_drift else "isolated-local-container",
        "platform": platform_record,
        "worker_mode": "docker-zone-b",
        "worker_isolation": "single-container",
        "verifier_isolation": "in_process",
        "platform_drift_allowed": bool(allow_drift),
    }
    if track is not None:
        report["track"] = track
    if task.cost_backend == "vivado":
        report["vivado_slots"] = resource_slots.vivado_slots()
    return report


def _bounded_host_tail(path, max_bytes=4096):
    try:
        data = Path(path).read_bytes()
    except OSError:
        return ""
    return data[-max_bytes:].decode("utf-8", "replace")


def _publish(root, report):
    runs.publish(root / (report["evaluation_id"] + ".json"), report)
    return report


def grade(root, *, image, grade_timeout=3600, allow_platform_drift=False, track=None,
          provenance=None):
    root = Path(root)
    if isinstance(grade_timeout, bool) or not isinstance(grade_timeout, int) or grade_timeout <= 0:
        raise ValueError("grade timeout must be a positive integer")
    task, receipt, sources = runs.replay(root)
    task_record = json.loads((root / "task.json").read_text(encoding="utf-8"))
    platform_record = task_record.get("platform") or {}
    recorded_manifest = platform_record.get("manifest_digest")
    if not recorded_manifest:
        raise ValueError("task has no platform manifest digest; prepare/run it with cfubench first")
    recorded_image = platform_record.get("image_digest")
    actual_image = opencode.docker_image_digest(
        image, platform_digest=None if allow_platform_drift else recorded_manifest
    )
    if not allow_platform_drift and recorded_image and actual_image != recorded_image:
        raise ValueError("solver image digest does not match task preparation")
    if not allow_platform_drift:
        current_platform = platform_snapshot.ensure_snapshot().digest
        if current_platform != recorded_manifest:
            raise ValueError(
                "platform snapshot changed since task preparation "
                f"({recorded_manifest} -> {current_platform}); "
                "use --allow-platform-drift for local debugging"
            )
    evaluation = "bench_" + uuid4().hex
    base = _base_report(task, receipt, task_record, evaluation, actual_image,
                        allow_platform_drift, track)
    base.update(runs.network_metadata(root))
    if isinstance(provenance, dict):
        base.update(provenance)
    try:
        state, pending = grading._check_state(task, evaluation, sources)
    except grading.InvalidSubmission as exc:
        return _publish(root, {**base, "status": "invalid", "reason": str(exc)})
    except (RuntimeError, ValueError, OSError) as exc:
        return _publish(root, {**base, "status": "infra_error", "reason": str(exc)})

    try:
        with tempfile.TemporaryDirectory(prefix="cfubench-grade-") as temporary:
            base_dir = Path(temporary)
            input_dir = base_dir / "input"
            out_dir = base_dir / "out"
            scratch_dir = base_dir / "scratch"
            home_dir = base_dir / "home"
            for path in (input_dir, out_dir, scratch_dir, home_dir):
                path.mkdir(mode=0o700)
            job = _build_input(input_dir, state, task, sources)
            container_name = f"cfubench-grade-{evaluation}"
            command = worker_command(
                input_dir=input_dir, out_dir=out_dir, scratch_dir=scratch_dir,
                home_dir=home_dir, image=actual_image, container_name=container_name,
            )
            stdout_path = base_dir / "worker.stdout"
            stderr_path = base_dir / "worker.stderr"
            timed_out = False
            code = None
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                try:
                    proc = subprocess.run(
                        command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                        timeout=grade_timeout, env=opencode._docker_env(),
                    )
                    code = proc.returncode
                except subprocess.TimeoutExpired:
                    timed_out = True
                finally:
                    opencode._docker_remove(container_name)
            if timed_out or code != 0:
                reason = "grade_timeout" if timed_out else f"worker_exit_{code}"
                report = {**base, "status": "infra_error", "reason": reason}
                stderr_tail = _bounded_host_tail(stderr_path)
                if stderr_tail:
                    report["worker_stderr_tail"] = stderr_tail
                return _publish(root, report)
            try:
                observations = json.loads(
                    read_output_text(out_dir, "observations.json", max_bytes=4 * 1024 * 1024)
                )
            except (OSError, ValueError) as exc:
                return _publish(root, {**base, "status": "infra_error",
                                       "reason": f"unsafe_or_missing_grade_output: {exc}"})
            if not isinstance(observations, dict):
                return _publish(root, {**base, "status": "infra_error",
                                       "reason": "invalid_grade_observations"})
            if observations.get("worker_error"):
                return _publish(root, {**base, "status": "infra_error",
                                       "reason": str(observations["worker_error"]),
                                       **({"worker_stderr_tail": _bounded_host_tail(stderr_path)}
                                          if _bounded_host_tail(stderr_path) else {})})
            try:
                verdict = judge(
                    task, job, out_dir, observations=observations,
                    host_run_dir=Path(grading.ROOT) / state["run_root"] / "grade_vivado",
                )
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                return _publish(root, {**base, "status": "infra_error", "reason": str(exc)})
            report = {**base, **verdict}
            if report.get("status") != "passed":
                _persist_grade_logs(root, evaluation, out_dir, base_dir, observations, report)
            return _publish(root, report)
    except (RuntimeError, ValueError, OSError) as exc:
        return _publish(root, {**base, "status": "infra_error", "reason": str(exc)})
