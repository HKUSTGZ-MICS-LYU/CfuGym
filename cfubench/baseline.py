"""No-LLM reference baseline checks for a task preset.

This runs the same reference software build and scalar simulation as the Zone B
judge, but skips all solver and candidate steps.  Use it before a benchmark
batch: a task whose reference baseline cannot build, simulate, verify and
report positive cycles is not eligible for a scored run.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from . import benchmark, docker_grade, embench, grading, opencode, platform_snapshot, runs, storage


SCHEMA = "cfubench-baseline/1"


def _validate_args(args, tasks):
    if not isinstance(args.timeout, int) or isinstance(args.timeout, bool) or args.timeout <= 0:
        raise ValueError("--timeout must be a positive integer")
    if not args.image:
        raise ValueError("--image is required")
    for name in tasks:
        embench.Task(
            name, args.hw_lang, args.cost_backend,
            fpga_part=args.fpga_part,
            target_frequency_mhz=args.target_frequency_mhz,
            max_yosys_cells=args.max_yosys_cells,
            eda_timeout=args.eda_timeout,
            vivado_threads=args.vivado_threads,
        )


def _batch_dir(args):
    explicit = getattr(args, "batch_id", None)
    if explicit is not None:
        if not benchmark.BATCH_ID_RE.fullmatch(explicit):
            raise ValueError("--batch-id must match [A-Za-z0-9_-]{1,40}")
        candidates = [explicit]
    else:
        candidates = [
            f"baseline-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{uuid4().hex[:4]}"
            for _ in range(20)
        ]
    for batch_id in candidates:
        batch_dir = runs.run_dir(f"{batch_id}-baseline")
        if not batch_dir.exists():
            return batch_id, batch_dir
        if explicit is not None:
            raise ValueError(f"baseline batch already exists: {batch_id}")
    raise ValueError("could not allocate a unique baseline batch ID; pass --batch-id")


def _verdict(name, returncode, observations):
    """Translate one reference-only worker result into a baseline record."""
    if not isinstance(observations, dict):
        return {
            "status": "infra_error", "reason": "missing_or_invalid_observations",
            "verify_line": None, "cycles": None,
        }
    if observations.get("worker_error"):
        return {
            "status": "infra_error", "reason": str(observations["worker_error"]),
            "verify_line": None, "cycles": None,
        }
    steps = observations.get("steps") if isinstance(observations.get("steps"), dict) else {}
    task = embench.Task(name, "verilog", "yosys")
    gate, ok = docker_grade._gate_reference(task, observations, steps)
    if ok:
        return {
            "status": "passed",
            "reason": None,
            "verify_line": gate.get("verify_line"),
            "cycles": gate.get("cycles"),
        }
    reason = gate.get("reason") or "reference_invalid"
    return {
        "status": "failed" if reason == "reference_invalid" else "infra_error",
        "reason": reason,
        "verify_line": gate.get("verify_line"),
        "cycles": gate.get("cycles"),
        "gates": {"reference": gate},
    }


def check_task(task, args, *, image_id, batch_dir):
    evaluation = "baseline_" + uuid4().hex[:12]
    state = None
    started = time.monotonic()
    record = {
        "task": task.name,
        "hw_lang": task.hw_lang,
        "cost_backend": task.cost_backend,
        "status": "infra_error",
        "reason": None,
        "elapsed_s": 0.0,
    }
    try:
        state = grading.prepare_state(task, evaluation)
        root = Path(grading.ROOT)
        workspace = root / state["run_root"] / "workspace" / f"embench_{task.name}"
        with tempfile.TemporaryDirectory(prefix="cfubench-baseline-") as temporary:
            base = Path(temporary)
            input_dir = base / "input"
            out_dir = base / "out"
            scratch_dir = base / "scratch"
            home_dir = base / "home"
            for path in (input_dir, out_dir, scratch_dir, home_dir):
                path.mkdir(mode=0o700)
            shutil.copytree(workspace / "reference", input_dir / "reference")
            job = docker_grade._build_job(task, state, {})
            job["reference_only"] = True
            job["step_timeouts"] = {
                "reference_sw": args.timeout,
                "reference_sim": args.timeout,
            }
            (input_dir / "job.json").write_text(
                json.dumps(job, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            container = f"cfubench-baseline-{task.name}-{uuid4().hex[:8]}"
            command = docker_grade.worker_command(
                input_dir=input_dir, out_dir=out_dir, scratch_dir=scratch_dir,
                home_dir=home_dir, image=image_id, container_name=container,
            )
            timed_out = False
            code = None
            try:
                proc = subprocess.run(
                    command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, timeout=args.timeout * 2 + 120,
                    env=opencode._docker_env(), text=True,
                )
                code = proc.returncode
                worker_tail = (proc.stdout or "")[-8192:]
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                worker_tail = ((exc.stdout or "") if isinstance(exc.stdout, str)
                               else (exc.stdout or b"").decode("utf-8", "replace"))[-8192:]
            finally:
                opencode._docker_remove(container)
            observations = None
            try:
                observations = json.loads(
                    docker_grade.read_output_text(
                        out_dir, "observations.json", max_bytes=4 * 1024 * 1024
                    )
                )
            except (OSError, ValueError):
                pass
            if timed_out:
                verdict = {"status": "infra_error", "reason": "baseline_worker_timeout"}
            elif code != 0:
                verdict = {
                    "status": "infra_error",
                    "reason": f"baseline_worker_exit_{code}",
                }
            else:
                verdict = _verdict(task.name, code, observations)
            record.update(verdict)
            if worker_tail:
                record["worker_tail"] = worker_tail
            if verdict.get("status") != "passed":
                log_root = batch_dir / "logs" / task.name
                log_root.mkdir(parents=True, exist_ok=True)
                for name in ("observations.json", "worker_tail.txt"):
                    source = (out_dir / name) if name == "observations.json" else None
                    if source is not None and source.is_file():
                        shutil.copyfile(source, log_root / name)
                if worker_tail:
                    (log_root / "worker_tail.txt").write_text(worker_tail,
                                                               encoding="utf-8")
                for log in sorted((out_dir / "logs").glob("*.log")):
                    try:
                        data = docker_grade.read_output_text(
                            out_dir, f"logs/{log.name}", max_bytes=256 * 1024
                        )
                    except (OSError, ValueError):
                        continue
                    (log_root / log.name).write_text(data, encoding="utf-8")
                record["logs"] = str(log_root)
        record["status"] = verdict.get("status", "infra_error")
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        record["status"] = "infra_error"
        record["reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        if state is not None:
            target = Path(grading.ROOT) / state["run_root"]
            if target.exists():
                storage.rmtree(target)
        record["elapsed_s"] = round(max(0.0, time.monotonic() - started), 3)
    return record


def dispatch(args):
    preset, tasks, weights = benchmark.select_tasks(args)
    _validate_args(args, tasks)
    platform_obj = platform_snapshot.ensure_snapshot()
    image_id = opencode.docker_image_digest(args.image, platform_digest=platform_obj.digest)
    batch_id, batch_dir = _batch_dir(args)
    batch_dir.mkdir(mode=0o700, parents=True)
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started_mono = time.monotonic()
    results = []
    for name in tasks:
        task = embench.Task(
            name, args.hw_lang, args.cost_backend,
            fpga_part=args.fpga_part,
            target_frequency_mhz=args.target_frequency_mhz,
            max_yosys_cells=args.max_yosys_cells,
            eda_timeout=args.eda_timeout,
            vivado_threads=args.vivado_threads,
        )
        record = check_task(task, args, image_id=image_id, batch_dir=batch_dir)
        results.append(record)
        print(
            f"baseline {name}: {record.get('status')} "
            f"{record.get('reason') or ''}".rstrip(),
            file=sys.stderr, flush=True,
        )
    if any(record.get("status") == "infra_error" for record in results):
        status = "infra_error"
    elif all(record.get("status") == "passed" for record in results):
        status = "passed"
    else:
        status = "failed"
    summary_path = batch_dir / "summary.json"
    summary = {
        "schema": SCHEMA,
        "status": status,
        "batch_id": batch_id,
        "result": str(summary_path),
        "preset": preset,
        "tasks": list(tasks),
        "weights": dict(weights) if isinstance(weights, dict) else None,
        "image": args.image,
        "image_digest": image_id,
        "platform_manifest_digest": platform_obj.digest,
        "hw_lang": args.hw_lang,
        "cost_backend": args.cost_backend,
        "timeout": args.timeout,
        "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(max(0.0, time.monotonic() - started_mono), 3),
        "results": results,
    }
    runs.publish(summary_path, summary)
    return summary
