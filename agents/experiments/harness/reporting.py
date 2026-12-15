"""Aggregation: records -> runs.csv / failures.csv / pass_at_k.csv / summary.md."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from agents.experiments.harness import history, layers, metrics, naming, parsing
from agents.cfu_design_agent.runtime import provenance

RUNS_COLUMNS = [
    "exp_id", "run_name", "run_id", "model_config", "model", "benchmark", "suite",
    "layer", "hw_lang", "hw_lang_observed",
    "ablation_scheme", "ablation_flags", "ablation_observed",
    "conformance_mode", "conformance_promote", "max_conformance_runs",
    "conformance_mode_observed", "conformance_promote_observed", "max_conformance_runs_observed",
    "repeat", "max_iters", "verify_submissions", "max_verify_submissions",
    "answer_repairs_used", "max_answer_repairs", "preverify_repairs_used", "max_preverify_repairs",
    "status", "framework_status", "implementation_design_type", "implementation_design_type_source", "exit_code", "stopped_at",
    "failure_class", "failure_rung", "failure_detail",
    "repairs_used", "attempt_index", "pass_at_1", "pass_at_3", "pass_at_5",
    "sim_ok", "sim_attempts", "verify_failures", "reference_cycles", "cfu_cycles", "speedup_x100",
    "sim_terminal_reason", "correctness_ok", "timing_ok", "performance_valid", "observed_speedup_x100",
    "measurement_protocol", "measurement", "benchmark_integrity", "measurement_notice",
    "speedup_ratio_x", "display_speedup_x100", "display_speedup_source", "cost_backend", "cost_status", "resource_valid", "resource_status",
    "resource_part", "resource_phase", "resource_provenance", "resource_warning",
    *metrics.RESOURCE_FIELDS,
    "yosys_cells", "yosys_wire_bits",
    # --loop ledger (per-round measured values, not final-candidate performance)
    "loop_ledger", "loop_rounds_total", "loop_rounds_measured", "loop_best_round",
    "loop_final_round", "loop_first_speedup_x100", "loop_best_speedup_x100",
    "loop_final_speedup_x100", "loop_first_cfu_lut", "loop_best_cfu_lut",
    "loop_gain_speedup_x100", "loop_gain_cfu_lut", "loop_rounds",
    "token_calls", "token_in", "token_out", "token_total", "token_cached_in",
    "token_usage_source", "token_usage_complete", "token_usage_warnings", "current_performance", "last_observed_valid_performance", "historical_best_performance",
    "wall_seconds", "profile_cache_status", "visibility", "infra_retries",
    "parse_warnings", "run_dir", "framework_run_dir", "report_path",
    "started_at", "finished_at",
]

FAILURES_COLUMNS = [
    "exp_id", "run_name", "model", "benchmark", "layer", "hw_lang", "repeat", "kind", "attempt",
    "failure_class", "failure_rung", "trigger_rung", "repair_target",
    "decision_source", "budget_exhausted", "detail", "evidence",
    "historical_best_speedup_x100", "historical_best_protocol", "historical_best_evidence",
]

PASS_AT_K_COLUMNS = [
    "model", "benchmark", "layer", "hw_lang", "runs", "complete_runs",
    "pass_at_1_budget", "pass_at_3_budget", "pass_at_5_budget",
    "pass_at_1_sample", "pass_at_3_sample", "pass_at_5_sample",
    "pass_at_1_ci95", "pass_at_3_ci95", "pass_at_5_ci95",
    "attempt_index_median", "first_try_rate",
    "calls_mean", "tokens_mean", "verify_failures_mean", "usage_missing_runs",
    "infra_cost_calls", "infra_cost_known_tokens",
    "tokens_per_complete_mean", "wall_h_per_complete_mean",
    "speedup_samples", "speedup_valid_runs",
    *[f"speedup_ratio_x_{stat}" for stat in metrics.STAT_NAMES],
    *[f"speedup_x100_{stat}" for stat in metrics.STAT_NAMES],
    "measurement_protocols", "speedup_warning",
    "cost_backends", "resource_samples", "resource_warning",
    *[f"{field}_{stat}" for field in metrics.RESOURCE_FIELDS for stat in ("samples", *metrics.STAT_NAMES)],
    "yosys_cells_median", "failure_classes",
    "loop_runs", "loop_rounds_measured_mean", "loop_first_speedup_x100_median",
    "loop_best_speedup_x100_median",
    "loop_gain_speedup_x100_median", "loop_gain_cfu_lut_median", "loop_warning",
]


def record_hw_lang(record: dict) -> str:
    """The language a record belongs to: observed evidence, then scheduled, then default.

    Records collected before the language dimension existed carry neither field;
    the harness never scheduled anything but the agent default back then, so they
    resolve to ``spinal`` and keep their historical single-cell aggregation.
    """
    for key in ("hw_lang_observed", "hw_lang"):
        lang = naming.normalize_hw_lang(record.get(key))
        if lang:
            return lang
    return naming.DEFAULT_HW_LANG


def _cell_parts(cell) -> tuple[str, str, str, str, dict]:
    """Normalize a cell to ``(layer, model, benchmark, hw_lang, metrics_row)``.

    Language-aware cells are 5-tuples; the historical 4-tuple shape (no language
    dimension) stays readable so archived callers and tests keep working.
    """
    if len(cell) == 5:
        layer, model, benchmark, hw_lang, row = cell
        return str(layer), str(model), str(benchmark), str(hw_lang or ""), row
    layer, model, benchmark, row = cell
    return str(layer), str(model), str(benchmark), "", row


def load_records(exp_dir: Path) -> list[dict]:
    records = []
    runs_dir = exp_dir / "runs"
    if not runs_dir.exists():
        return records
    for record_path in sorted(runs_dir.glob("*/record.json")):
        try:
            data = json.loads(record_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("terminal"):
            data.setdefault("layer", "full")
            # Pre-language records ran the agent default; say so instead of
            # leaving the CSV empty (the cell key resolves through this too).
            data.setdefault("hw_lang", naming.DEFAULT_HW_LANG)
            data.setdefault("hw_lang_observed", "unknown")
            # Re-aggregating an older archive must not resurrect a draft as a
            # success. Prefer its archived sim gate; disk evidence is used only
            # when the framework artifacts were not already marked stale.
            if "implementation_design_type" not in data:
                gates = data.get("gates") or {}
                upstream = data.get("status") in {"failed", "blocked", "needs_iteration"} and data.get("stopped_at") not in {"", None, "sim", "cost", "review", "final_report"}
                sources = []
                if upstream:
                    for name in ("implementation_sw", "implementation_hw"):
                        gate = gates.get(name) or {}
                        if isinstance(gate, dict) and gate.get("ok") is True and "design_type" in gate:
                            sources.append((name, {"implementation_design_type": gate["design_type"]}))
                else:
                    sources.append(("sim_gate", gates.get("sim") or {}))
                fw = data.get("framework_run_dir")
                if fw and not data.get("stale_framework_artifacts"):
                    root = Path(fw)
                    for name in (("run.yaml",) if upstream else ("10_validation/sim.yaml", "10_validation/embench.yaml", "run.yaml")):
                        path = root / name
                        try:
                            start = datetime.fromisoformat(str(data.get("started_at") or "").replace("Z", "+00:00"))
                            finish = datetime.fromisoformat(str(data.get("finished_at") or "").replace("Z", "+00:00"))
                            if start.tzinfo is None or finish.tzinfo is None or not start.timestamp() <= path.stat().st_mtime <= finish.timestamp():
                                continue
                        except (ValueError, OverflowError, OSError):
                            continue
                        sources.append((name, parsing.load_yaml(path, [], name)))
                for source_name, source in sources:
                    if isinstance(source, dict) and "implementation_design_type" in source:
                        data["implementation_design_type"] = source["implementation_design_type"]
                        data["implementation_design_type_source"] = source_name
                        break
            if data.get("status") == "complete" and not metrics.successful(data):
                data["framework_status"] = "complete"
                data["status"] = "draft" if data.get("implementation_design_type") == "draft" else "invalid_implementation_design_type"
            data["measurement_protocol"] = str(data.get("measurement_protocol") or "legacy")
            # Old archive C/T/P=true describes an observed simulation, not a
            # final candidate that later failed its implementation/build rung.
            if not data.get("last_observed_valid_performance"):
                try:
                    data["last_observed_valid_performance"] = provenance.archived_performance(
                        data, evidence=provenance.archive_evidence(record_path))
                except OSError:
                    pass
            if data.get("status") in {"failed", "blocked", "needs_iteration", "initialized"} and data.get("stopped_at") not in {"sim", "cost", "review", "final_report"}:
                data["current_performance"] = {"performance_valid": False, "candidate_matches": False,
                    "reason": "final candidate stopped before simulation", "scope": "current_candidate"}
                data["performance_valid"] = False
                for field in ("speedup_x100", "reference_cycles", "cfu_cycles", "correctness_ok", "timing_ok"):
                    data[field] = None
            # Re-evaluate old archives from their immutable evidence, read-only.
            fw = data.get("framework_run_dir")
            data["historical_best_performance"] = history.best_speedup(data, Path(fw)) if fw else {}
            records.append(data)
    records.sort(key=lambda r: (str(r.get("model_config")), str(r.get("benchmark")),
                                layers._layer_order(r.get("layer")), record_hw_lang(r),
                                int(r.get("repeat") or 0)))
    return records


def write_runs_csv(records: list[dict], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUNS_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = {key: metrics._fmt(record.get(key)) for key in RUNS_COLUMNS}
            row["measurement_protocol"] = str(record.get("measurement_protocol") or "legacy")
            if record.get("status") == "complete" and not metrics.successful(record):
                row["framework_status"] = "complete"
                row["status"] = "draft" if record.get("implementation_design_type") == "draft" else "invalid_implementation_design_type"
            for k in metrics.PASS_AT_K:
                row[f"pass_at_{k}"] = metrics._fmt(metrics._pass_flag(record, k))
            row["speedup_ratio_x"] = metrics._fmt(metrics.speedup_ratio(record))
            best = record.get("historical_best_performance") or {} if history.is_floor_failure(record) else {}
            current = record.get("current_performance") or {}
            valid = (("implementation_design_type" not in record or record["implementation_design_type"] in ("complete", "legacy"))
                     and record.get("performance_valid") is True and current.get("performance_valid") is True
                     and current.get("candidate_matches") is True
                     and current.get("speedup_x100") == record.get("speedup_x100")
                     and record.get("speedup_x100") is not None)
            row["display_speedup_x100"] = metrics._fmt(best["speedup_x100"] if best else record.get("speedup_x100") if valid else None)
            row["display_speedup_source"] = "historical_best_candidate" if best else "current_candidate" if valid else "unavailable"
            if "implementation_design_type" in record and record["implementation_design_type"] not in ("complete", "legacy"):
                row["observed_speedup_x100"] = metrics._fmt(record.get("observed_speedup_x100", record.get("speedup_x100")))
                row["speedup_x100"] = ""
                row["performance_valid"] = "False"
                if not best and row["observed_speedup_x100"]:
                    row["display_speedup_x100"] = row["observed_speedup_x100"]
                    row["display_speedup_source"] = "draft_diagnostic" if record["implementation_design_type"] == "draft" else "invalid_type_diagnostic"
            for key in ("measurement", "benchmark_integrity", "current_performance", "last_observed_valid_performance", "historical_best_performance", "resource_provenance", "loop_rounds"):
                if isinstance(record.get(key), dict):
                    row[key] = json.dumps(record[key], sort_keys=True)
            writer.writerow(row)


def write_failures_csv(records: list[dict], path: Path) -> None:
    rows = []
    for record in records:
        failure = record.get("failure") or {}
        if failure:
            rows.append({
                "exp_id": record.get("exp_id"), "run_name": record.get("run_name"),
                "model": record.get("model_config"), "benchmark": record.get("benchmark"),
                "layer": record.get("layer", "full"), "hw_lang": record_hw_lang(record),
                "repeat": record.get("repeat"), "kind": "terminal",
                "attempt": record.get("attempt_index"),
                "failure_class": failure.get("failure_class"),
                "failure_rung": failure.get("failure_rung"),
                "trigger_rung": "", "repair_target": "", "decision_source": "",
                "budget_exhausted": failure.get("budget_exhausted"),
                "detail": failure.get("failure_detail"),
                "evidence": (record.get("evidence") or {}).get("report", ""),
                "historical_best_speedup_x100": (record.get("historical_best_performance") or {}).get("speedup_x100"),
                "historical_best_protocol": (record.get("historical_best_performance") or {}).get("measurement_protocol"),
                "historical_best_evidence": json.dumps((record.get("historical_best_performance") or {}).get("evidence") or {}, sort_keys=True),
            })
        for episode in record.get("episodes") or []:
            rows.append({
                "exp_id": record.get("exp_id"), "run_name": record.get("run_name"),
                "model": record.get("model_config"), "benchmark": record.get("benchmark"),
                "layer": record.get("layer", "full"), "hw_lang": record_hw_lang(record),
                "repeat": record.get("repeat"), "kind": episode.get("kind", "repair"),
                "attempt": record.get("attempt_index"),
                "failure_class": "", "failure_rung": "",
                "trigger_rung": episode.get("trigger_rung", ""),
                "repair_target": episode.get("repair_target", ""),
                "decision_source": episode.get("decision_source", ""),
                "budget_exhausted": "", "detail": episode.get("detail", ""),
                "evidence": episode.get("evidence", ""),
            })
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FAILURES_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: metrics._fmt(row.get(key)) for key in FAILURES_COLUMNS})


def write_pass_at_k_csv(cells: list, path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PASS_AT_K_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for cell in cells:
            layer, model, benchmark, hw_lang, metrics_row = _cell_parts(cell)
            row = {"model": model, "benchmark": benchmark, "layer": layer, "hw_lang": hw_lang}
            row.update(metrics_row)
            writer.writerow({key: metrics._fmt(row.get(key)) for key in PASS_AT_K_COLUMNS})


def _ablation_summary_lines(cells: list, meta: dict | None = None) -> list[str]:
    """Use archived definitions: old experiments must not acquire new semantics."""
    meta = meta or {}
    stored = meta.get("layers") or {}
    parts = [_cell_parts(cell) for cell in cells]
    seen = {part[0] for part in parts}
    scheme = meta.get("ablation_scheme")
    if scheme == layers.V2_ABLATION_SCHEME:
        version = 2
    elif scheme in (layers.ABLATION_SCHEME, layers.ISA_PAIR_SCHEME):
        version = 3
    else:
        version = 3 if seen & {"l3-devconf", "l4-ir"} else 2 if seen & {"l2-vis", "l3-ir"} else 1
    vocabulary = (layers.ABLATION_LAYERS if version == 3 else layers.V2_ABLATION_LAYERS
                  if version == 2 else layers.LEGACY_ABLATION_LAYERS)
    order = list(stored) or list(vocabulary)
    layers_present = [name for name in order if name in seen]
    layers_present += sorted(seen - set(layers_present))
    lines = ["## Ablation ladder", ""]
    if scheme == layers.ISA_PAIR_SCHEME:
        lines.append("A0 and A1 keep extended visibility and LLVM IR, with conformance off. "
                     "Only A1 enables ISA Contract. Historical A2 is not scheduled here.")
    elif version == 3:
        lines.append("Layers add ISA Contract -> visibility (basic -> extended) -> dev conformance -> LLVM IR; "
                     "L0-2 use conformance off, L3-4 use dev evidence only, with no promotion. "
                     "The v3 stage-local conformance budget is 2 runs; archived values below take precedence. "
                     "This cumulative ladder is not a full factorial design.")
    elif version == 2:
        lines.append("Layers add ISA Contract -> visibility (basic -> extended) -> LLVM IR; "
                     "conformance is OFF throughout (historical v2). This cumulative ladder is not a full factorial design.")
    else:
        lines.append("Historical v1 ladder: ISA Contract -> Conformance -> LLVM IR; "
                     "Conformance means the legacy required YAML-oracle gate, not dev evidence. "
                     "Definitions below are taken from the archived experiment when available.")
    if version in (2, 3):
        lines.append("Visibility-none means basic (workload/interface/scaffolds remain readable), not zero context.")
    lines.append("")
    lines.append("| layer | adds | visibility | conformance mode | promote | max conformance runs | agent flags |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for layer in layers_present:
        entry = {**vocabulary.get(layer, {}), **stored.get(layer, {})}
        flags = " ".join(entry.get("flags", ())) or "(none)"
        visibility = entry.get("visibility") or meta.get("visibility") or "not recorded"
        mode = entry.get("conformance_mode", "off" if version == 2 else "legacy gate" if layer in {"l2-conf", "full"} and version == 1 else "unknown")
        promote = entry.get("conformance_promote", "unknown")
        budget = entry.get("max_conformance_runs", "unknown")
        lines.append(f"| {layer} | {entry.get('adds', '?')} | {visibility} | {mode} | {promote} | {budget} | `{flags}` |")
    lines.append("")
    lines.append("### Layer comparison (pass@k budget, k=1/3/5; complete/runs)")
    lines.append("")
    # A language column only appears when the experiment really has more than
    # one hardware language, so a single-language archive keeps its old shape.
    langs = sorted({part[3] for part in parts if part[3]})
    show_lang = len(langs) > 1
    by_key = {(layer, model, benchmark, hw_lang): m
              for layer, model, benchmark, hw_lang, m in parts}
    pairs = sorted({(model, benchmark, hw_lang)
                    for _layer, model, benchmark, hw_lang, _m in parts})
    lines.append("| model | benchmark | " + ("hw_lang | " if show_lang else "")
                 + " | ".join(layers_present) + " |")
    lines.append("| --- | --- | " + ("--- | " if show_lang else "")
                 + " | ".join("---" for _ in layers_present) + " |")
    for model, benchmark, hw_lang in pairs:
        row = [model, benchmark] + ([hw_lang] if show_lang else [])
        for layer in layers_present:
            m = by_key.get((layer, model, benchmark, hw_lang))
            if not m:
                row.append("—")
                continue
            triple = "/".join(metrics._fmt(m.get(f"pass_at_{k}_budget")) or "—" for k in metrics.PASS_AT_K)
            row.append(f"{triple} ({m['complete_runs']}/{m['runs']})")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return lines


def _hw_lang_summary_lines(cells: list) -> list[str]:
    """Side-by-side hardware-language comparison; empty for a single language."""
    parts = [_cell_parts(cell) for cell in cells]
    langs = sorted({part[3] for part in parts if part[3]})
    if len(langs) < 2:
        return []
    by_key = {(model, benchmark, hw_lang): m
              for _layer, model, benchmark, hw_lang, m in parts}
    pairs = sorted({(model, benchmark) for _l, model, benchmark, _lang, _m in parts})
    lines = ["## Hardware language comparison", "",
             "Each cell is one (model, benchmark, hardware language) group; languages never pool "
             "into one number. Rows are complete/runs, pass@1/3/5 budget estimators, median "
             "speedup of valid successful runs and mean post-route CFU LUT (n). "
             "Blank means no valid evidence, never zero.", "",
             "| model | benchmark | " + " | ".join(langs) + " |",
             "| --- | --- | " + " | ".join("---" for _ in langs) + " |"]
    for model, benchmark in pairs:
        row = [model, benchmark]
        for lang in langs:
            m = by_key.get((model, benchmark, lang))
            if not m:
                row.append("—")
                continue
            triple = "/".join(metrics._fmt(m.get(f"pass_at_{k}_budget")) or "—" for k in metrics.PASS_AT_K)
            lut = m.get("vivado_cfu_lut_mean")
            lut_text = (f"{metrics._fmt(lut)} ({m.get('vivado_cfu_lut_samples', 0)})"
                        if lut is not None else "—")
            row.append(f"{m['complete_runs']}/{m['runs']} | {triple} | "
                       f"{metrics._fmt(m.get('speedup_ratio_x_median')) or '—'} | {lut_text}")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("Per-language caveats: verilog/amaranth skip the Scala static encoding check and "
                 "fixed-result lint (Verilator/Yosys syntax and synthesis checks apply instead), "
                 "and amaranth adds an emission step. A language with no complete run is reported "
                 "as unavailable under the current gates, not as a zero speedup.")
    lines.append("")
    return lines


def _loop_summary_lines(cells: list) -> list[str]:
    """--loop ledger summary; empty when no run in the experiment has a ledger."""
    parts = [_cell_parts(cell) for cell in cells]
    if not any(m.get("loop_runs") for *_rest, m in parts):
        return []
    lines = ["## Loop rounds (per-round measured ledger, not final-candidate performance)", "",
             "Values come from each run's `12_review/optimization_rounds.yaml`: the first and best "
             "MEASURED round and their difference. The delivered candidate is chosen separately, so "
             "a positive gain here is not a delivery guarantee, and rounds of different measurement "
             "protocols are never pooled (see the notice column).", "",
             "| model | benchmark | hw_lang | runs with ledger | measured rounds (mean) | "
             "first speedup×100 | best speedup×100 | gain ×100 (median) | gain CFU LUT (median) | notice |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for layer, model, benchmark, hw_lang, m in parts:
        if not m.get("loop_runs"):
            continue
        lines.append(
            f"| {model} | {benchmark} | {hw_lang or '—'} | {m.get('loop_runs', 0)} "
            f"| {metrics._fmt(m.get('loop_rounds_measured_mean'))} "
            f"| {metrics._fmt(m.get('loop_first_speedup_x100_median'))} "
            f"| {metrics._fmt(m.get('loop_best_speedup_x100_median'))} "
            f"| {metrics._fmt(m.get('loop_gain_speedup_x100_median'))} "
            f"| {metrics._fmt(m.get('loop_gain_cfu_lut_median'))} "
            f"| {str(m.get('loop_warning') or '—').replace('|', '/')} |")
    lines.append("")
    return lines


def write_summary_md(exp_dir: Path, meta: dict, records: list[dict], cells: list) -> Path:
    parts = [_cell_parts(cell) for cell in cells]
    lines = [f"# Experiment {meta.get('exp_id', exp_dir.name)}", ""]
    if meta.get('stop_on_deadline') and meta.get('ablation_scheme') == layers.ISA_PAIR_SCHEME:
        lines.extend(["> Raw attempt diagnostics only. Includes legacy retries and excludes infrastructure "
                      "failures from some metrics. Use `accept.csv` for deadline-based A0/A1/A2 acceptance; "
                      "post-accept performance is not comparable across arms.", ""])
    lines.append(f"- generated_at: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"- estimand: {metrics.ESTIMAND_HELP}")
    lines.append(f"- git: {meta.get('git_commit', '?')} (dirty={meta.get('git_dirty')})")
    lines.append(f"- runs: {len(records)}")
    langs = sorted({part[3] for part in parts if part[3]})
    show_lang = len(langs) > 1
    if show_lang:
        lines.append(f"- hardware languages: {', '.join(langs)}")
    lines.append("")

    # The layer column only earns its space when the experiment is ablated; the
    # language column only when more than one hardware language was scheduled.
    layers_seen = {part[0] for part in parts}
    show_layer = bool(layers_seen - {"full"})

    def header(*columns: str, layer_always: bool = False) -> str:
        cols = ["model", "benchmark"]
        if show_layer or layer_always:
            cols.append("layer")
        if show_lang:
            cols.append("hw_lang")
        cols.extend(columns)
        return "| " + " | ".join(cols) + " |"

    def rule(*columns: str, layer_always: bool = False) -> str:
        count = 2 + (1 if (show_layer or layer_always) else 0) + (1 if show_lang else 0) + len(columns)
        return "| " + " | ".join("---" for _ in range(count)) + " |"

    def row(model, benchmark, layer, hw_lang, *values, layer_always: bool = False) -> str:
        cols = [str(model), str(benchmark)]
        if show_layer or layer_always:
            cols.append(str(layer))
        if show_lang:
            cols.append(str(hw_lang or "—"))
        cols.extend(str(value) for value in values)
        return "| " + " | ".join(cols) + " |"

    for k in metrics.PASS_AT_K:
        lines.append(f"## pass@{k} (budget estimator)")
        lines.append("")
        lines.append(header("runs", "complete", f"pass@{k}", "CI95", "sample", "attempts(med)"))
        lines.append(rule("runs", "complete", f"pass@{k}", "CI95", "sample", "attempts(med)"))
        for layer, model, benchmark, hw_lang, m in parts:
            lines.append(row(
                model, benchmark, layer, hw_lang,
                m["runs"], m["complete_runs"],
                metrics._fmt(m.get(f"pass_at_{k}_budget")), m.get(f"pass_at_{k}_ci95", ""),
                metrics._fmt(m.get(f"pass_at_{k}_sample")), metrics._fmt(m.get("attempt_index_median")),
            ))
        lines.append("")

    if show_layer:
        lines.extend(_ablation_summary_lines(cells, meta))
    lines.extend(_hw_lang_summary_lines(cells))

    lines.append("## Failure breakdown (failure_class)")
    lines.append("")
    lines.append(header("failure classes"))
    lines.append(rule("failure classes"))
    for layer, model, benchmark, hw_lang, m in parts:
        lines.append(row(model, benchmark, layer, hw_lang, m.get("failure_classes") or "—"))
    lines.append("")

    lines.extend([
        "## Embench measurement protocols", "",
        "Cold single invocation (`cold_single_invocation_v1`) uses no warmup and local/global "
        "scale factors 1. Timing includes original preparation, memory and CFU configuration; "
        "it is not pure math-kernel latency. Missing protocol evidence is labelled `legacy`.",
        "New and legacy measurements are not comparable. A mixed-protocol cell has no speedup "
        "statistics; pass@k, effort and cost statistics are unaffected. Integrity gate status is "
        "not proof of true operation equivalence or an arbitrary semantic anti-cheat guarantee.",
        "", header("complete-run protocols", "notice", layer_always=True),
        rule("complete-run protocols", "notice", layer_always=True),
    ])
    for layer, model, benchmark, hw_lang, m in parts:
        lines.append(row(model, benchmark, layer, hw_lang,
                         m.get("measurement_protocols") or "—",
                         m.get("speedup_warning") or "—", layer_always=True))
    lines.append("")

    lines.extend(["## Speedup-floor failures: historical best", "",
                  "Historical candidate measurements only, not final-candidate measurements or successful runs. "
                  "Blank means no provably eligible history; see runs.csv for candidate provenance and snapshot hash.",
                  "", "| run | model | benchmark | final candidate (ratio×) | historical best (ratio×) | protocol | evidence snapshot |",
                  "| --- | --- | --- | --- | --- | --- | --- |"])
    for record in records:
        if not history.is_floor_failure(record):
            continue
        best = record.get("historical_best_performance") or {}
        value = best.get("speedup_x100")
        snapshot = (best.get("evidence") or {}).get("snapshot", "")
        final = record.get("speedup_x100")
        lines.append(f"| {record.get('run_name', '')} | {record.get('model_config', '')} | "
                     f"{record.get('benchmark', '')} | {metrics._fmt(final / 100) if isinstance(final, (int, float)) else '—'} | "
                     f"{metrics._fmt(value / 100) if value is not None else '—'} | "
                     f"{best.get('measurement_protocol', '')} | {snapshot} |")
    lines.append("")

    lines.append("## Cost of successful runs")
    lines.append("")
    lines.append(header("tokens/run", "wall h/run", "speedup median (ratio×)",
                        "yosys cells (generic, not FPGA LUTs)"))
    lines.append(rule("tokens/run", "wall h/run", "speedup median (ratio×)",
                      "yosys cells (generic, not FPGA LUTs)"))
    for layer, model, benchmark, hw_lang, m in parts:
        lines.append(row(
            model, benchmark, layer, hw_lang,
            metrics._fmt(m.get("tokens_per_complete_mean")),
            metrics._fmt(m.get("wall_h_per_complete_mean")),
            metrics._fmt(m.get("speedup_ratio_x_median")),
            metrics._fmt(m.get("yosys_cells_median")),
        ))
    lines.append("")

    lines.extend([
        "## Speed Up of valid successful runs (ratio×)", "",
        "Ratios are stored speedup_x100 / 100 (105 means 1.05×), not percentages. "
        "Only complete, non-infrastructure runs with valid current performance contribute. "
        "Empty groups stay blank; a single sample has identical min/max/mean/median. "
        "Mixed measurement protocols are not pooled (valid runs and pooled samples are reported separately).",
        "", header("samples", "valid runs", "min (ratio×)", "max (ratio×)",
                   "mean (ratio×)", "median (ratio×)", layer_always=True),
        rule("samples", "valid runs", "min (ratio×)", "max (ratio×)",
             "mean (ratio×)", "median (ratio×)", layer_always=True),
    ])
    for layer, model, benchmark, hw_lang, m in parts:
        values = [metrics._fmt(m.get(f"speedup_ratio_x_{stat}")) for stat in metrics.STAT_NAMES]
        lines.append(row(model, benchmark, layer, hw_lang,
                         m.get("speedup_samples", 0), m.get("speedup_valid_runs", 0), *values,
                         layer_always=True))
    lines.extend([
        "", "## Vivado resources of successful runs (post-route)", "",
        "Only successful current-candidate Vivado cost evidence with matching input/evaluation provenance contributes. "
        "SoC and CFU hierarchy are separate scopes. BRAM is in 36k tiles (fractional values allowed); "
        "LUT/FF/DSP are counts. Entries show mean (available sample count). "
        "Missing/unsupported resources stay blank, never zero-filled or inferred from Yosys generic cells. "
        "Per-metric min/max/mean/median are retained in pass_at_k.csv.",
        "", header("backend", "scope", "valid resource runs", "LUT mean (n)", "FF mean (n)",
                   "BRAM36 mean (n)", "DSP mean (n)", "notice", layer_always=True),
        rule("backend", "scope", "valid resource runs", "LUT mean (n)", "FF mean (n)",
             "BRAM36 mean (n)", "DSP mean (n)", "notice", layer_always=True),
    ])
    for layer, model, benchmark, hw_lang, m in parts:
        for scope in ("soc", "cfu"):
            values = []
            for name in ("lut", "ff", "bram_36k", "dsp"):
                field = f"vivado_{scope}_{name}"
                mean = m.get(f"{field}_mean")
                values.append(f"{metrics._fmt(mean)} ({m.get(f'{field}_samples', 0)})" if mean is not None else "")
            notice = str(m.get("resource_warning") or "").replace("|", "/").replace("\n", " ")
            if not m.get("resource_samples") and not notice:
                notice = "unsupported/unavailable: no matching successful Vivado resource evidence"
            lines.append(row(model, benchmark, layer, hw_lang,
                             m.get("cost_backends", "unknown"), scope, m.get("resource_samples", 0),
                             *values, notice, layer_always=True))
    lines.append("")

    lines.extend(_loop_summary_lines(cells))

    lines.append("## Request usage completeness")
    lines.append("")
    lines.append("Costs use one final known usage per request ID, including failed requests. Unknown usage is missing, not zero; known subtotals are lower bounds. Infrastructure attempts remain outside pass@k, but their observed cost is retained.")
    lines.append("")
    lines.append(header("missing-usage model runs", "infra calls", "infra known tokens (lower bound)",
                        layer_always=True))
    lines.append(rule("missing-usage model runs", "infra calls", "infra known tokens (lower bound)",
                      layer_always=True))
    for layer, model, benchmark, hw_lang, m in parts:
        lines.append(row(model, benchmark, layer, hw_lang,
                         m.get("usage_missing_runs", 0), m.get("infra_cost_calls", 0),
                         m.get("infra_cost_known_tokens", 0), layer_always=True))
    lines.append("")
    lines.append("## Run effort & verification load (means over all runs)")
    lines.append("")
    lines.append("calls/run and tokens/run are LLM effort per attempted run; "
                 "verify failures/run counts simulation attempts where correctness "
                 "verification (the benchmark's verify oracle / fail symbol / the "
                 "harness result comparison) rejected the accelerated build.")
    lines.append("")
    lines.append(header("calls/run", "tokens/run", "verify failures/run"))
    lines.append(rule("calls/run", "tokens/run", "verify failures/run"))
    for layer, model, benchmark, hw_lang, m in parts:
        lines.append(row(model, benchmark, layer, hw_lang,
                         metrics._fmt(m.get("calls_mean")), metrics._fmt(m.get("tokens_mean")),
                         metrics._fmt(m.get("verify_failures_mean"))))
    lines.append("")

    infra_runs = [r for r in records if (r.get("infra") or {}).get("infra")]
    lines.append("## Infrastructure incidents")
    lines.append("")
    if not infra_runs:
        lines.append("none")
    else:
        lines.append("| run | kind | reason | retry |")
        lines.append("| --- | --- | --- | --- |")
        for record in infra_runs:
            infra = record["infra"]
            lines.append(
                f"| {record.get('run_name')} | {infra.get('infra_kind')} "
                f"| {str(infra.get('infra_reason', ''))[:80]} | infra{record.get('infra_retries', 0)} |"
            )
    lines.append("")
    lines.append("Details per run: `runs/<run_name>/record.json` (+ `failure.json`); "
                 "tables: `results/runs.csv`, `results/failures.csv`, `results/pass_at_k.csv`.")
    lines.append("")

    path = exp_dir / "results" / "summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def aggregate(exp_dir: Path, meta: dict, bootstrap_iters: int = 10000) -> dict:
    records = load_records(exp_dir)
    # One cell per (layer, model, benchmark, hardware language): ablation layers
    # and hardware languages of the same model x benchmark pair must never pool
    # into one number.
    by_cell: dict[tuple[str, str, str, str], list[dict]] = {}
    for record in records:
        key = (str(record.get("layer") or "full"),
               str(record.get("model_config")), str(record.get("benchmark")),
               record_hw_lang(record))
        by_cell.setdefault(key, []).append(record)
    cells = []
    for (layer, model, benchmark, hw_lang), cell_records in sorted(
            by_cell.items(), key=lambda kv: (layers._layer_order(kv[0][0]), kv[0][1], kv[0][2], kv[0][3])):
        cells.append((layer, model, benchmark, hw_lang,
                      metrics.cell_metrics(cell_records, bootstrap_iters)))

    results = exp_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    write_runs_csv(records, results / "runs.csv")
    write_failures_csv(records, results / "failures.csv")
    write_pass_at_k_csv(cells, results / "pass_at_k.csv")
    summary = write_summary_md(exp_dir, meta, records, cells)
    return {"records": len(records), "cells": len(cells), "summary": str(summary)}
