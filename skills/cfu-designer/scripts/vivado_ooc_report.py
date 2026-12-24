#!/usr/bin/env python3
"""Run a fixed out-of-context Vivado CFU timing probe and write a compact summary.

This is a host-side probe, not the official whole-SoC grade. It constrains only
the CFU top's ``clk`` port at the requested frequency and reports internal
register-to-register timing plus CFU resource usage. It intentionally makes no
claim about SoC boundary paths, whole-SoC routing, or final Fmax.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import sys
from typing import Any


_SCRIPT_DIR = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_vivado = _load("_cfugym_vivado_ooc_runtime", _SCRIPT_DIR.parents[2] / "agents/cfu_design_agent/runtime/vivado.py")
_ppa = _load("_cfugym_vivado_ppa_report", _SCRIPT_DIR / "vivado_ppa_report.py")


def _within(path: Path, root: Path) -> bool:
    return path.is_relative_to(root)


def _validate(run_dir: Path, rtl_root: Path, files: list[Path], out_dir: Path,
              *, part: str, frequency: float, threads: int) -> tuple[Path, Path, Path, list[Path]]:
    run, root, out = (Path(p).resolve() for p in (run_dir, rtl_root, out_dir))
    if not run.is_dir() or not root.is_dir():
        raise ValueError("run_dir and rtl_root must exist")
    if not _within(root, run) or not _within(out, run) or out == run:
        raise ValueError("RTL input and output must be confined to the run")
    if _within(out, root) or _within(root, out):
        raise ValueError("Output must not overlap source RTL")
    if not re.fullmatch(r"xc[a-z0-9]+-[a-z0-9-]+", part):
        raise ValueError("Invalid FPGA part token")
    if not math.isfinite(frequency) or not 0 < frequency <= 1000:
        raise ValueError("target frequency must be in (0, 1000] MHz")
    if isinstance(threads, bool) or int(threads) != threads or not 1 <= int(threads) <= 64:
        raise ValueError("threads must be an integer in [1, 64]")
    resolved: list[Path] = []
    for raw in files:
        original = Path(raw)
        if original.is_symlink():
            raise ValueError(f"symlinked RTL file is not allowed: {original.name}")
        path = original.resolve()
        if not _within(path, root) or not path.is_file():
            raise ValueError(f"RTL file missing or outside rtl_root: {path.name}")
        if path.suffix.lower() not in {".v", ".sv"}:
            raise ValueError(f"unsupported RTL suffix: {path.name}")
        if path.stat().st_size > 32 * 1024 * 1024:
            raise ValueError(f"invalid RTL file: {path.name}")
        resolved.append(path)
    if not resolved or len(resolved) != len(set(resolved)):
        raise ValueError("explicit, nonempty, duplicate-free RTL fileset required")
    texts: dict[Path, str] = {}
    for path in resolved:
        text = path.read_text(encoding="utf-8")
        cleaned = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
        if re.search(r"\bmodule\s+(?:MiCoSocSim\w*|\w*Testbench)\b", cleaned, re.I):
            raise ValueError("simulator/testbench module is forbidden")
        if not re.search(r"\bmodule\s+AgentCfu\b", cleaned):
            raise ValueError("RTL must define module AgentCfu")
        if re.search(r"`include\b|\$readmem[hb]\s*\(", cleaned):
            raise ValueError("includes and readmem are not supported by the OOC probe")
        texts[path] = text
    return run, root, out, resolved


def _num(metrics: dict[str, str], key: str) -> float | None:
    return _vivado.number(metrics.get(key))


def _summary(metrics: dict[str, str], area_text: str, *, part: str, frequency: float,
             returncode: int | None, execution_issue: str | None,
             elapsed: float | None, issues: list[dict[str, str]]) -> dict[str, Any]:
    area = _vivado.parse_utilization(area_text)
    setup = _num(metrics, "cfu.internal.setup.slack_ns")
    hold = _num(metrics, "cfu.internal.hold.slack_ns")
    setup_fail = _num(metrics, "cfu.internal.setup.failing_endpoints")
    hold_fail = _num(metrics, "cfu.internal.hold.failing_endpoints")
    timing_closed = (
        setup is not None and hold is not None and setup >= 0 and hold >= 0
        and setup_fail == 0 and hold_fail == 0
    )
    route = {
        key: {"0": False, "1": True}.get(metrics.get("route." + key, ""))
        for key in ("fully_routed", "errors_in_routes", "fully_placed")
    }
    drc = {
        key: _num(metrics, "drc." + key)
        for key in ("errors", "critical_warnings", "warnings")
    }
    phase = metrics.get("phase") or "not_started"
    flow_error = metrics.get("flow.error")
    if flow_error:
        issues.append({"code": "flow_error", "detail": str(flow_error)[:500]})
    if returncode != 0:
        issues.append({"code": "tool_exit", "detail": f"Vivado return code: {returncode!r}"})
    if execution_issue:
        issues.append({"code": "execution", "detail": str(execution_issue)[:500]})
    if phase != "post_route":
        issues.append({"code": "incomplete_phase", "detail": "Full OOC place/route evidence required"})
    for key in ("lut", "ff", "bram_36k", "dsp"):
        if area.get(key) is None:
            issues.append({"code": "missing_area", "detail": f"Missing CFU {key}"})
    if setup is None or hold is None:
        issues.append({"code": "missing_timing", "detail": "Missing internal register-to-register timing"})
    return {
        "schema": "cfubench-vivado-ooc/1",
        "backend": "vivado",
        "mode": "out_of_context",
        "top": "AgentCfu",
        "part": part,
        "target_frequency_mhz": frequency,
        "phase": phase,
        "status": "ok" if not issues else "failed",
        "timing_closed": timing_closed,
        "setup_slack_ns": setup,
        "hold_slack_ns": hold,
        "setup_tns_ns": _num(metrics, "cfu.internal.setup.total_negative_slack_ns"),
        "hold_tns_ns": _num(metrics, "cfu.internal.hold.total_negative_slack_ns"),
        "setup_failing_endpoints": setup_fail,
        "hold_failing_endpoints": hold_fail,
        "lut": area.get("lut"),
        "ff": area.get("ff"),
        "bram_36k": area.get("bram_36k"),
        "dsp": area.get("dsp"),
        "route": route,
        "drc": drc,
        "vivado_version": metrics.get("vivado.version") or None,
        "elapsed_seconds": elapsed,
        "issues": issues,
        "note": ("Out-of-context CFU-only estimate. Excludes SoC boundary "
                 "paths, whole-SoC routing, and final Fmax; clock skew is not "
                 "modeled (HD.CLK_SRC unset)."),
    }


def execute(args: argparse.Namespace) -> dict[str, Any]:
    files = list(args.rtl or [])
    run_dir, root, out, files = _validate(
        args.run_dir, args.rtl_root, files, args.out_dir,
        part=args.part, frequency=args.target_frequency_mhz, threads=args.threads,
    )
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("timeout must be positive")
    out.mkdir(parents=True, exist_ok=False)
    staged_root = out / "inputs"
    staged_root.mkdir()
    staged = []
    for path in files:
        dest = staged_root / path.name
        shutil.copyfile(path, dest)
        if _vivado.sha256_file(dest) != _vivado.sha256_file(path):
            raise ValueError("RTL changed while staging")
        staged.append(dest)
    manifest = out / "files.txt"
    manifest.write_text("".join(str(p) + "\n" for p in staged), encoding="utf-8")
    tcl = _SCRIPT_DIR / "vivado_ooc.tcl"
    argv = ["vivado", "-mode", "batch", "-notrace", "-source", str(tcl),
            "-log", str(out / "vivado.log"), "-journal", str(out / "vivado.jou"),
            "-tclargs", str(manifest), str(out), str(args.target_frequency_mhz),
            str(args.threads), args.part]
    issues: list[dict[str, str]] = []
    result: dict[str, Any] = {}
    try:
        result = _ppa.run_process(argv, out, out / "console.log", args.timeout)
    except OSError as exc:
        issues.append({"code": "launch_failed", "detail": f"{type(exc).__name__}: {exc}"[:500]})
    metrics: dict[str, str] = {}
    area_text = ""
    for name in ("metrics.tsv", "utilization.rpt"):
        path = out / name
        if path.is_file() and path.resolve().is_relative_to(out):
            text = path.read_text(encoding="utf-8", errors="replace")
            if name == "metrics.tsv":
                try:
                    metrics = _vivado.parse_metrics_tsv(text)
                except ValueError as exc:
                    issues.append({"code": "metrics_invalid", "detail": str(exc)[:500]})
            else:
                area_text = text
    metrics.setdefault("part", args.part)
    metrics.setdefault("target_frequency_mhz", str(args.target_frequency_mhz))
    summary = _summary(
        metrics, area_text, part=args.part, frequency=args.target_frequency_mhz,
        returncode=result.get("returncode"), execution_issue=result.get("execution_issue"),
        elapsed=result.get("elapsed_seconds"), issues=issues,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run-dir", required=True, type=Path)
    result.add_argument("--rtl-root", required=True, type=Path)
    result.add_argument("--rtl", action="append", type=Path, required=True)
    result.add_argument("--out-dir", required=True, type=Path)
    result.add_argument("--part", default=_vivado.DEFAULT_PART)
    result.add_argument("--target-frequency-mhz", type=float, default=100.0)
    result.add_argument("--threads", type=int, default=4)
    result.add_argument("--timeout", type=float, default=120.0)
    return result


def main(argv: list[str] | None = None) -> int:
    try:
        summary = execute(parser().parse_args(argv))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Vivado OOC probe error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": summary["status"], "timing_closed": summary["timing_closed"],
                      "setup_slack_ns": summary["setup_slack_ns"],
                      "hold_slack_ns": summary["hold_slack_ns"]}, sort_keys=True))
    return 0 if summary["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
