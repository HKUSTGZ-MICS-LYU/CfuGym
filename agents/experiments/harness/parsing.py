"""Parsing the agent's stable machine-readable output surfaces.

``parse_cli_stdout`` reads the CLI's ``status=``/``summary:`` lines;
``parse_report`` reads ``report.md``; ``load_yaml`` is the never-raising YAML
loader every collector uses.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

# Token-usage regex blocks: same estimand, two stable surfaces (the CLI prints
# token_usage at exit; report.md "## Token Usage" fills in what a crashed
# process never printed).
CLI_TOKEN_PATTERNS = (
    ("token_calls", r"^\s*calls\s+= (\d+)"),
    ("token_in", r"^\s*input_tokens=\s*(\d+)"),
    ("token_out", r"^\s*output_tokens=\s*(\d+)"),
    ("token_total", r"^\s*total_tokens=\s*(\d+)"),
)
REPORT_TOKEN_PATTERNS = (
    ("token_calls", r"^- llm_calls: (\d+)"),
    ("token_in", r"^- input tokens: (\d+)"),
    ("token_out", r"^- output tokens: (\d+)"),
    ("token_total", r"^- total tokens: (\d+)"),
)


def _token_usage(text: str, patterns) -> dict:
    usage: dict = {}
    for key, pattern in patterns:
        m = re.search(pattern, text, re.M)
        if m:
            usage[key] = int(m.group(1))
    return usage


def parse_conformance(text: str, *, report: bool = False) -> dict:
    """Read explicit observations only; never infer a mode from today's default."""
    out: dict = {}
    prefix = r"^-\s*(?:conformance[_ -])?" if report else r"^\s*conformance[_ -]"
    for key, name, value in (
        ("conformance_mode", "mode", r"(off|dev|gate)"),
        ("conformance_promote", "promote", r"(true|false|True|False)"),
        ("max_conformance_runs", "max[_ -](?:conformance[_ -])?runs", r"(\d+)"),
    ):
        pattern = (r"^\s*max_conformance_runs\s*[:=]\s*" + value if not report and key == "max_conformance_runs"
                   else prefix + name + r"\s*[:=]\s*`?" + value)
        match = re.search(pattern, text, re.M)
        if match:
            raw = match.group(1)
            out[key] = (raw.lower() == "true" if key == "conformance_promote"
                        else int(raw) if key == "max_conformance_runs" else raw)
    # Existing reports state promotion in the authority line, not a boolean key.
    if report and out.get("conformance_mode") == "dev" and "authority: EVIDENCE only" in text:
        out.setdefault("conformance_promote", "promotion enabled:" in text)
    return out


def parse_cli_stdout(text: str) -> dict:
    """Parse the stable machine-readable CLI lines (status=, summary:, ...)."""
    out: dict = {}
    m = re.search(r"^status=(\S+)", text, re.M)
    if m:
        out["status"] = m.group(1)
    m = re.search(r"^termination=(\S+)", text, re.M)
    if m:
        out["termination_reason"] = m.group(1)
    m = re.search(r"^stopped_at=(\S+)", text, re.M)
    if m:
        out["stopped_at"] = m.group(1)
    m = re.search(r"^report=(\S+)", text, re.M)
    if m:
        out["report_path"] = m.group(1)
    m = re.search(r"^visibility=(\S+)", text, re.M)
    if m:
        out["visibility"] = m.group(1)
    # The CLI prints hw_lang only for a non-default language (see cli.py), so an
    # absent line is not evidence of ``spinal`` on its own.
    m = re.search(r"^hw_lang=(\S+)", text, re.M)
    if m:
        out["hw_lang"] = m.group(1)
    m = re.search(r"^\s*speedup\s+= (\d+(?:\.\d+)?)x", text, re.M)
    if m:
        out["speedup_x100"] = int(round(float(m.group(1)) * 100))
    m = re.search(r"^\s*yosys_cost\s+= top=(\S+) cells=(\d+) wire_bits=(\d+) memories=(\d+) memory_bits=(\d+)", text, re.M)
    if m:
        out["yosys_cost"] = {
            "top": m.group(1), "cells": int(m.group(2)), "wire_bits": int(m.group(3)),
            "memories": int(m.group(4)), "memory_bits": int(m.group(5)),
        }
    out.update(parse_conformance(text))
    out.update(_token_usage(text, CLI_TOKEN_PATTERNS))
    return out


def parse_report(text: str, warnings: list[str]) -> dict:
    """Parse report.md status, gate verdicts, and repair/submission counters."""
    out: dict = {}
    m = re.search(r"^Status: (\w+)", text, re.M)
    if m:
        out["status"] = m.group(1)
    m = re.search(r"^- verify submissions: (\d+)/(\d+)", text, re.M)
    if m:
        out["verify_submissions"] = int(m.group(1))
        out["max_verify_submissions"] = int(m.group(2))
    m = re.search(r"^- answer repairs used: (\d+)/(\d+)", text, re.M)
    if m:
        out["answer_repairs_used"] = int(m.group(1))
        out["max_answer_repairs"] = int(m.group(2))
    m = re.search(r"^- pre-verify repairs used: (\d+)/(\d+)", text, re.M)
    if m:
        out["preverify_repairs_used"] = int(m.group(1))
        out["max_preverify_repairs"] = int(m.group(2))
    m = re.search(r"^- repairs used: (\d+)/(\d+) \(iteration=(\d+)\)", text, re.M)
    if m:
        out["repairs_used"] = int(m.group(1))
        out["max_repairs"] = int(m.group(2))
        out["iteration"] = int(m.group(3))
    m = re.search(r"^- stopped at: (\S+)", text, re.M)
    if m:
        out["stopped_at"] = m.group(1)
    # Same rule as the CLI line: the report states the hardware language only
    # when it is not the default one.
    m = re.search(r"^Hardware language: (\S+)", text, re.M)
    if m:
        out["hw_lang"] = m.group(1)

    gates: dict = {}
    section = re.search(r"^## Gates\n(.*?)(?=^## )", text, re.M | re.S)
    if section:
        for line in section.group(1).splitlines():
            m = re.match(r"^- ([A-Za-z0-9_]+): (\{.*\})$", line)
            if not m:
                continue
            try:
                gates[m.group(1)] = ast.literal_eval(m.group(2))
            except (ValueError, SyntaxError) as exc:
                warnings.append(f"report gate {m.group(1)} unparsed: {exc}")
    else:
        warnings.append("report.md has no '## Gates' section")
    out["gates"] = gates
    for key in ("termination", "current_performance", "last_observed_valid_performance"):
        match = re.search(r"^- " + key + r": (\{.*\})$", text, re.M)
        if match:
            try:
                value = ast.literal_eval(match.group(1))
                if isinstance(value, dict):
                    out[key] = value
            except (ValueError, SyntaxError) as exc:
                warnings.append(f"report {key} unparsed: {exc}")

    # The report's "## Ablation" section is the framework's own record of which
    # --no-* switches were active; collection cross-checks it against the layer
    # the harness intended so silently ignored switches are flagged.
    ablation = re.search(r"^## Ablation\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    out["ablation_flags"] = re.findall(r"`(--no-[a-z-]+)`", ablation.group(1)) if ablation else []

    # "## Token Usage" fallback: the CLI prints token_usage at exit, but a
    # crashed/hung process never gets there while report.md already carries the
    # totals.  Same estimand as the CLI block, just another stable surface.
    out["token_usage"] = _token_usage(text, REPORT_TOKEN_PATTERNS)
    conformance = re.search(r"^## Conformance[^\n]*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    out.update(parse_conformance(conformance.group(1), report=True) if conformance else {})
    hardware_cost = re.search(r"^## Hardware Cost\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if hardware_cost:
        cost_text = hardware_cost.group(1)
        if "current validated FPGA PPA;" in cost_text:
            out["ppa_current_valid"] = True
        elif "historical FPGA evidence;" in cost_text or "current partial/failed FPGA evidence;" in cost_text:
            out["ppa_current_valid"] = False
    return out


def load_json(path: Path, warnings: list[str], label: str) -> dict:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(errors="replace"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError) as exc:
        warnings.append(f"{label} unparsed: {exc}")
        return {}


def load_yaml(path: Path, warnings: list[str], label: str) -> dict:
    if not path.exists():
        return {}
    try:
        import yaml

        data = yaml.safe_load(path.read_text(errors="replace"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:  # noqa: BLE001 - collection must never crash
        warnings.append(f"{label} unparsed: {exc}")
        return {}
