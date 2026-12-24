"""Explicit opt-in repair/optimize track for sealed cfubench submissions.

This is deliberately separate from the default one-submit/one-grade protocol:
each round gets a new immutable receipt, and only a small whitelist of J
verdict metrics is returned to the next solver invocation. Heavy per-round
directories are pruned as soon as they are no longer needed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
from uuid import uuid4

from . import codex, egress_proxy, embench, llm_config, llm_proxy, opencode, platform_snapshot, runs, storage


FEEDBACK_SCHEMA = "cfubench-repair-feedback/1"
STATUSES = frozenset({"passed", "failed", "invalid", "infra_error",
                      "agent_error", "timeout"})
STAGES = frozenset({"reference", "hw_build", "sw_build", "sim", "cost"})
REASON_CODES = frozenset({
    "speedup_floor", "result_mismatch", "result_missing", "verify_failed",
    "cfu_status_missing", "cfu_execution_error", "no_timing", "no_verification",
    "yosys_failed", "yosys_stat_invalid", "yosys_cell_budget", "cost_failed",
    "fpga_ppa", "vivado_failed", "vivado_slot_wait", "vivado_summary_invalid",
    "frozen_soc_invalid", "reference_invalid", "reference_sw_failed",
    "reference_sw_timeout", "reference_sim_failed", "reference_sim_timeout",
    "amaranth_emit_failed", "soc_gen_failed", "cfu_sw_failed", "cfu_sim_failed",
    "gen_agent_cfu_failed", "invalid", "infra_error", "grade_timeout",
    "agent_error", "timeout", "other",
})


def _write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, indent=2)
            stream.write("\n")
        os.replace(temp, path)
    finally:
        try:
            temp.unlink()
        except OSError:
            pass


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _rmtree(path: Path) -> None:
    storage.rmtree(path)


def _clean_heavy(root: Path) -> None:
    """Drop the large disposable parts of a round workspace."""
    storage.clean_heavy(root)


def feedback_payload(report: dict, *, round_number: int, mode: str) -> dict:
    """Project a J report to the bounded repair-track feedback whitelist."""
    report = report if isinstance(report, dict) else {}
    gates = report.get("gates") if isinstance(report.get("gates"), dict) else {}
    sim = gates.get("sim") if isinstance(gates.get("sim"), dict) else {}
    cost = gates.get("cost") if isinstance(gates.get("cost"), dict) else {}
    reference = gates.get("reference") if isinstance(gates.get("reference"), dict) else {}
    def integer(value):
        return value if isinstance(value, int) and not isinstance(value, bool) else None
    def enum(value, allowed, fallback=None):
        return value if isinstance(value, str) and value in allowed else fallback
    def reason(value, status):
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if isinstance(value, str):
            if value in REASON_CODES:
                return value
            if re.fullmatch(r"worker_exit_\d+", value):
                return value
        if status in ("infra_error", "invalid", "agent_error", "timeout"):
            return status
        return "other"
    status = enum(report.get("status"), STATUSES, "infra_error")
    return {
        "schema": FEEDBACK_SCHEMA,
        "round": round_number,
        "mode": mode,
        "status": status,
        "stage": enum(report.get("stage"), STAGES),
        "reason": reason(report.get("reason"), status),
        "reference_cycles": integer(reference.get("cycles")),
        "sim": {
            "correctness_ok": sim.get("correctness_ok"),
            "timing_ok": sim.get("timing_ok"),
            "terminal_reason": reason(sim.get("terminal_reason"), status),
            "reference_cycles": integer(sim.get("reference_cycles")),
            "cfu_cycles": integer(sim.get("cfu_cycles")),
            "speedup_x100": integer(sim.get("speedup_x100")),
            "cfu_execution_ok": (sim.get("cfu_execution") or {}).get("ok")
            if isinstance(sim.get("cfu_execution"), dict) else None,
        },
        "cost": {
            "ok": cost.get("ok"),
            "backend": enum(cost.get("backend"), frozenset({"yosys", "vivado"})),
            "reason": reason(cost.get("reason"), status) if cost.get("reason") else None,
            "num_cells": integer(cost.get("num_cells")),
            "max_yosys_cells": integer(cost.get("max_yosys_cells")),
        },
    }


def feedback_instruction(feedback: dict, *, round_number: int, max_rounds: int,
                         mode: str) -> str:
    return (
        f"\n\nREPAIR/OPTIMIZE TRACK FEEDBACK (round {round_number} of {max_rounds}, mode={mode}).\n"
        "The previous sealed submission was graded by the host judge. This is a separate "
        "explicit repair/optimize track, not the default one-submit benchmark. (If the previous "
        "round failed before producing a sealed submission, the feedback records that failure.) "
        "The bounded "
        "feedback below contains only whitelisted verdict metrics; it does not include logs, "
        "hidden verifier source or hidden drivers. Use it to make the smallest useful change, "
        "keep correctness and the public interfaces, and do not hard-code expected results.\n"
        "```json\n"
        + json.dumps(feedback, sort_keys=True, indent=2)
        + "\n```\n"
        + ("The previous submission did not pass; repair the reported failure."
           if mode == "repair" or feedback.get("status") != "passed"
           else "The previous submission passed; optimize speed/cost without regressing correctness.")
    )


def _error_feedback(status: str, reason: str, *, round_number: int, mode: str) -> dict:
    status = status if status in STATUSES else "infra_error"
    reason = reason if reason in REASON_CODES else status
    return {
        "schema": FEEDBACK_SCHEMA,
        "round": round_number,
        "mode": mode,
        "status": status,
        "stage": None,
        "reason": reason,
        "sim": {},
        "cost": {},
    }


def _rank(report: dict) -> tuple:
    report = report if isinstance(report, dict) else {}
    status = report.get("status")
    if status in ("invalid", "infra_error") or status is None:
        return (-1, 0, 0, -1, -10**18)
    gates = report.get("gates") if isinstance(report.get("gates"), dict) else {}
    sim = gates.get("sim") if isinstance(gates.get("sim"), dict) else {}
    cost = gates.get("cost") if isinstance(gates.get("cost"), dict) else {}
    speedup = sim.get("speedup_x100")
    cells = cost.get("num_cells")
    if cells is None and isinstance(cost.get("yosys_precheck"), dict):
        cells = cost["yosys_precheck"].get("num_cells")
    correctness = sim.get("correctness_ok") is True
    cost_ok = cost.get("ok") is True
    return (
        1 if status == "passed" else 0,
        1 if correctness and cost_ok else 0,
        1 if correctness else 0,
        speedup if isinstance(speedup, int) and not isinstance(speedup, bool) else -1,
        -(cells if isinstance(cells, int) and not isinstance(cells, bool) else 10**18),
    )


def _seed_work(root: Path, candidate: dict, allowed: set[str]) -> None:
    work = root / "work"
    for rel, text in sorted(candidate.items()):
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
            raise ValueError("invalid repair candidate path")
        if any(part in ("", ".", "..") for part in Path(rel).parts):
            raise ValueError("invalid repair candidate path")
        if rel not in allowed:
            raise ValueError("repair candidate is outside the editable whitelist")
        if not isinstance(text, str):
            raise ValueError("invalid repair candidate text")
        destination = work / rel
        current = work
        for part in Path(rel).parts:
            current = current / part
            try:
                if current.is_symlink():
                    raise ValueError("repair candidate path contains a symlink")
            except OSError:
                pass
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")


def _valid_reports(records: list[dict], reports_by_round: dict) -> list[dict]:
    return [record for record in records
            if record.get("report")
            and (reports_by_round.get(record["round"]) or {}).get("status")
            not in ("invalid", "infra_error", None)]


def _seed_candidate(seed_from: str, candidates_by_round: dict, records: list[dict],
                    reports_by_round: dict, last_candidate: dict | None) -> dict | None:
    if seed_from == "last":
        return last_candidate
    valid = _valid_reports(records, reports_by_round)
    if valid:
        best = max(valid, key=lambda record: _rank(reports_by_round.get(record["round"]) or {}))
        return candidates_by_round.get(best["round"], last_candidate)
    return last_candidate


def _usage_summary(root: Path) -> dict | None:
    usage = _read_json(root / "llm_usage.json")
    if not isinstance(usage, dict):
        return None
    data = usage.get("usage") if isinstance(usage.get("usage"), dict) else {}
    return {
        "calls": data.get("calls"),
        "total_tokens": data.get("total_tokens"),
        "budget_exhausted": data.get("budget_exhausted"),
        "exhausted_reason": data.get("exhausted_reason", ""),
    }


def _prune_rounds(manifest: dict, track_dir: Path) -> None:
    records = manifest["rounds"]
    keep = {record["run_id"] for record in records[-manifest["keep_rounds"]:]}
    if manifest.get("best_round") is not None:
        best = next((record for record in records
                     if record["round"] == manifest["best_round"]), None)
        if best is not None:
            keep.add(best["run_id"])
    for record in records:
        if record["run_id"] in keep or record.get("pruned"):
            continue
        try:
            _rmtree(runs.run_dir(record["run_id"]))
        except (OSError, ValueError):
            pass
        record["pruned"] = True


def dispatch(args, *, run_agent) -> dict:
    """Run an explicit repair/optimize track.

    ``run_agent`` is the same ``run_managed`` callback used by ``run``.
    """
    if args.timeout < 1:
        raise ValueError("timeout must be positive")
    if args.max_llm_calls < 0 or args.max_total_tokens < 0:
        raise ValueError("LLM budget limits must be non-negative")
    if args.max_rounds < 1:
        raise ValueError("max rounds must be positive")
    if args.keep_rounds < 1:
        raise ValueError("keep rounds must be positive")
    if isinstance(args.grade_timeout, bool) or not isinstance(args.grade_timeout, int) or args.grade_timeout <= 0:
        raise ValueError("grade timeout must be a positive integer")
    if (not embench.llm_budget_flags_are_default(args) and not args.llm_config
            and getattr(args, "agent", "opencode") != "codex"):
        raise ValueError("LLM budget flags require --llm-config")
    agent_name = getattr(args, "agent", "opencode")
    codex_spec = None
    if agent_name == "codex":
        if getattr(args, "plan_first", False):
            raise ValueError("--plan-first is only supported for --agent opencode")
        if args.config is not None:
            raise ValueError(
                "--config is OpenCode-specific; for Codex use --llm-config, "
                "--codex-profile, --codex-copy-config, or --codex-args"
            )
        codex_spec = codex.resolve_codex_spec(
            getattr(args, "codex_bin", "codex"),
            extra_args=codex.parse_extra_args(getattr(args, "codex_args", None)),
        )
    explicit_auth = getattr(args, "auth_mode", None)
    cfg = None
    recipe = None
    if args.llm_config:
        if explicit_auth == "host-login":
            raise ValueError("--auth-mode host-login cannot be combined with --llm-config")
        if args.config or args.model:
            raise ValueError("--llm-config cannot be combined with --config or --model")
        cfg = llm_config.load_config(Path(__file__).resolve().parents[1], args.llm_config)
        if not cfg.get("model"):
            raise ValueError("LLM config has no model")
        recipe = {
            "name": agent_name, "model": cfg["model"], "timeout": args.timeout,
            "network": args.allow_network,
            "network_mode": "host" if args.allow_network else "proxy_only",
            "network_track": "open" if args.allow_network else "closed",
            "auth_mode": "proxy",
            "custom_config": False,
            "plan_first": bool(getattr(args, "plan_first", False)),
            "llm_config": llm_config.describe(cfg, args.llm_config),
        }
        if codex_spec is not None:
            recipe["codex"] = codex.describe_spec(codex_spec)
    elif agent_name == "codex":
        if explicit_auth == "proxy":
            raise ValueError("--auth-mode proxy requires --llm-config")
        egress_proxy.parse_allowlist(getattr(args, "egress_allow", None))
        source_home = codex.default_codex_home(codex_spec, getattr(args, "codex_home", None))
        if not (source_home / "auth.json").is_file():
            raise ValueError(
                f"codex auth.json not found at {source_home / 'auth.json'}; "
                "run `codex login` first or pass --codex-home <dir>"
            )
        effective_model = args.model or codex_spec.alias_model or "default"
        effective_profile = getattr(args, "codex_profile", None) or codex_spec.alias_profile
        recipe = {
            "name": "codex", "model": effective_model, "timeout": args.timeout,
            "network": args.allow_network,
            "network_mode": "host" if args.allow_network else "egress_allowlist",
            "network_track": "open" if args.allow_network else "closed",
            "auth_mode": "host_login",
            "custom_config": bool(getattr(args, "codex_copy_config", False) or effective_profile),
            "plan_first": False,
            "codex": codex.describe_spec(codex_spec),
        }
    else:
        if explicit_auth == "proxy":
            raise ValueError("--auth-mode proxy requires --llm-config")
        if explicit_auth == "host-login":
            raise ValueError("--auth-mode host-login is currently supported only for --agent codex")
        if not embench.llm_budget_flags_are_default(args):
            raise ValueError("LLM budget flags require --llm-config")
        if not args.model or "/" not in args.model or args.model.startswith("-"):
            raise ValueError("expected provider/model, or use --llm-config")
        recipe = {
            "name": agent_name, "model": args.model, "timeout": args.timeout,
            "network": args.allow_network,
            "network_mode": "host" if args.allow_network else "none",
            "network_track": "open" if args.allow_network else "closed",
            "custom_config": bool(args.config),
            "plan_first": bool(getattr(args, "plan_first", False)),
        }
    task = embench.Task(args.task, args.hw_lang, args.cost_backend, fpga_part=args.fpga_part,
                        target_frequency_mhz=args.target_frequency_mhz,
                        max_yosys_cells=args.max_yosys_cells, eda_timeout=args.eda_timeout,
                        vivado_threads=args.vivado_threads)
    platform_obj = platform_snapshot.ensure_snapshot()
    image_id = opencode.docker_image_digest(args.image, platform_digest=platform_obj.digest)
    platform_info = {"manifest_digest": platform_obj.digest, "image_digest": image_id}
    track_id = args.run_id or ("repair-" + uuid4().hex[:12])
    track_dir = runs.run_dir(f"{track_id}-track")
    if track_dir.exists():
        raise ValueError(f"repair track already exists: {track_id}")
    round_ids = [f"{track_id}-r{number:02d}" for number in range(1, args.max_rounds + 1)]
    for round_id in round_ids:
        if runs.run_dir(round_id).exists():
            raise ValueError(f"round already exists: {round_id}")
    track_dir.mkdir(mode=0o700, parents=True)
    (track_dir / "reports").mkdir(mode=0o700)
    (track_dir / "feedback").mkdir(mode=0o700)
    manifest = {
        "schema": "cfubench-repair/1",
        "track_id": track_id,
        "mode": args.mode,
        "task": task.name,
        "hw_lang": task.hw_lang,
        "cost_backend": task.cost_backend,
        "platform": platform_info,
        "budget": {"max_llm_calls": args.max_llm_calls,
                   "max_total_tokens": args.max_total_tokens},
        "max_rounds": args.max_rounds,
        "keep_rounds": args.keep_rounds,
        "select": args.select,
        "seed_from": args.seed_from,
        "rounds": [],
        "best_round": None,
        "final": None,
        "stop_reason": None,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    user_extra = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else ""
    self_test = (
        f"Run `selftest --task {task.name} --hw-lang {task.hw_lang} "
        f"--frequency-mhz {task.target_frequency_mhz:g}` in the sandbox for a public "
        "compile/simulation check (it uses a public verifier stub and is not official grading). "
        "Use `--mode sw` for fast compile/link checks, `--mode unit --test "
        "/scratch/dev_tests/<name>.c [--link-workload]` for fast scalar-vs-CFU unit simulation, "
        "`--mode hw [--with-yosys]` for hardware/Yosys cell estimates, and `--mode full` "
        "(default) for the public Embench smoke test. Put self-tests under "
        "/scratch/dev_tests; /scratch is never part of the submission or official grading. "
    )
    originals, _ = task.sources()
    allowed_editable = set(originals)
    previous_feedback = None
    candidates_by_round = {}
    last_candidate = None
    reports_by_round = {}
    total_calls = 0
    total_tokens = 0
    selected_round = None
    stop_reason = None

    def manifest_write():
        _write_json(track_dir / "repair.json", manifest)

    manifest_write()
    for round_number in range(1, args.max_rounds + 1):
        if args.max_llm_calls > 0 and total_calls >= args.max_llm_calls:
            stop_reason = "budget_exhausted"
            break
        if args.max_total_tokens > 0 and total_tokens >= args.max_total_tokens:
            stop_reason = "budget_exhausted"
            break
        if args.max_llm_calls > 0:
            remaining_calls = max(0, args.max_llm_calls - total_calls)
        else:
            remaining_calls = 0
        if args.max_total_tokens > 0:
            remaining_tokens = max(0, args.max_total_tokens - total_tokens)
        else:
            remaining_tokens = 0
        round_args = argparse.Namespace(**vars(args))
        round_args.max_llm_calls = remaining_calls
        round_args.max_total_tokens = remaining_tokens
        round_id = round_ids[round_number - 1]
        round_root = runs.run_dir(round_id)
        if round_root.exists():
            raise ValueError(f"round already exists: {round_id}")
        seed_candidate = _seed_candidate(
            args.seed_from, candidates_by_round, manifest["rounds"],
            reports_by_round, last_candidate,
        )
        extra = user_extra
        if previous_feedback is not None:
            extra += feedback_instruction(
                previous_feedback, round_number=round_number - 1,
                max_rounds=args.max_rounds, mode=args.mode,
            )
        extra += llm_proxy.format_budget_instruction(
            timeout_s=args.timeout,
            max_llm_calls=remaining_calls if args.llm_config else None,
            max_total_tokens=remaining_tokens if args.llm_config else None,
            track_max_llm_calls=args.max_llm_calls if args.llm_config else None,
            track_max_total_tokens=args.max_total_tokens if args.llm_config else None,
        )
        record = {
            "round": round_number,
            "run_id": round_id,
            "status": "infra_error",
            "reason": "round did not complete",
            "agent_status": None,
            "report": None,
            "feedback": None,
            "usage": None,
            "pruned": False,
        }
        root = None
        fatal = False
        receipt = None
        candidate = None
        report = None
        try:
            round_recipe = {
                **recipe,
                "track": {"kind": "repair", "track_id": track_id, "mode": args.mode,
                          "round": round_number, "max_rounds": args.max_rounds},
                "track_budget": {"max_llm_calls": args.max_llm_calls,
                                 "max_total_tokens": args.max_total_tokens},
                "round_budget": {"max_llm_calls": remaining_calls,
                                 "max_total_tokens": remaining_tokens},
                "budget": {"max_llm_calls": remaining_calls,
                           "max_total_tokens": remaining_tokens},
            }
            try:
                root, instruction = runs.prepare(
                    task, round_id, extra=extra, recipe=round_recipe,
                    platform=platform_info, scratch="/scratch", self_test=self_test,
                    round_number=round_number, max_rounds=args.max_rounds,
                )
            except (OSError, ValueError, RuntimeError, KeyError):
                record["status"] = "infra_error"
                record["reason"] = "prepare_failed"
                previous_feedback = _error_feedback(
                    "infra_error", "infra_error", round_number=round_number, mode=args.mode)
                fatal = True
                raise RuntimeError("round preparation failed")
            if seed_candidate is not None:
                try:
                    _seed_work(root, seed_candidate, allowed_editable)
                except ValueError:
                    record["status"] = "infra_error"
                    record["reason"] = "seed_invalid"
                    previous_feedback = _error_feedback(
                        "infra_error", "infra_error", round_number=round_number, mode=args.mode)
                    fatal = True
                    raise RuntimeError("repair seed is invalid")
            print(f"Round {round_number}/{args.max_rounds} run: {round_id}", file=sys.stderr, flush=True)
            run_failed = None
            try:
                run_agent(root, instruction, round_args, cfg,
                          platform_repo=platform_obj.root, image=image_id)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                run_failed = exc
            agent_record = _read_json(root / "agent.json")
            if isinstance(agent_record, dict) and isinstance(agent_record.get("status"), str):
                record["agent_status"] = agent_record["status"]
            if (root / "submission.json").exists():
                try:
                    receipt = runs.replay(root)[1]
                except (OSError, ValueError) as exc:
                    record["status"] = "invalid"
                    record["reason"] = "invalid_submission"
                    previous_feedback = _error_feedback(
                        "invalid", "invalid", round_number=round_number, mode=args.mode)
                    fatal = True
                    raise RuntimeError("sealed submission is invalid") from exc
            elif run_failed is not None:
                agent_status = record["agent_status"]
                status = agent_status if agent_status in ("timeout", "agent_error") else "agent_error"
                record["status"] = status
                record["reason"] = status
                previous_feedback = _error_feedback(
                    status, status, round_number=round_number, mode=args.mode)
                continue
            else:
                try:
                    receipt = runs.seal(root)
                except ValueError:
                    record["status"] = "invalid"
                    record["reason"] = "invalid"
                    previous_feedback = _error_feedback(
                        "invalid", "invalid", round_number=round_number, mode=args.mode)
                    continue
                except (OSError, RuntimeError, KeyError):
                    record["status"] = "infra_error"
                    record["reason"] = "infra_error"
                    previous_feedback = _error_feedback(
                        "infra_error", "infra_error", round_number=round_number, mode=args.mode)
                    fatal = True
                    raise RuntimeError("submission sealing failed")
            payload = _read_json(root / "submission.json")
            if not isinstance(payload, dict) or not isinstance(payload.get("sources"), dict):
                record["status"] = "invalid"
                record["reason"] = "invalid_submission"
                previous_feedback = _error_feedback(
                    "invalid", "invalid", round_number=round_number, mode=args.mode)
                fatal = True
                raise RuntimeError("sealed submission has no source payload")
            candidate = payload["sources"]
            candidates_by_round[round_number] = candidate
            last_candidate = candidate
            from . import docker_grade
            try:
                report = docker_grade.grade(
                    root, image=image_id, grade_timeout=args.grade_timeout,
                    allow_platform_drift=False,
                    track={"kind": "repair", "track_id": track_id,
                           "mode": args.mode, "round": round_number},
                )
            except (OSError, ValueError, RuntimeError) as exc:
                record["status"] = "infra_error"
                record["reason"] = "infra_error"
                previous_feedback = _error_feedback(
                    "infra_error", "infra_error", round_number=round_number, mode=args.mode)
                fatal = True
                raise RuntimeError("grading failed") from exc
            reports_by_round[round_number] = report
            report_path = track_dir / "reports" / f"round-{round_number:02d}.json"
            _write_json(report_path, report)
            feedback = feedback_payload(report, round_number=round_number, mode=args.mode)
            feedback_path = track_dir / "feedback" / f"round-{round_number:02d}.json"
            _write_json(feedback_path, feedback)
            previous_feedback = feedback
            record.update({
                "status": feedback.get("status"),
                "stage": feedback.get("stage"),
                "reason": feedback.get("reason"),
                "report": report_path.relative_to(track_dir).as_posix(),
                "feedback": feedback_path.relative_to(track_dir).as_posix(),
                "candidate_digest": receipt["candidate_digest"],
            })
            evaluation_id = report.get("evaluation_id")
            if (task.cost_backend != "vivado" and isinstance(evaluation_id, str)
                    and re.fullmatch(r"bench_[0-9a-f]{32}", evaluation_id)):
                _rmtree(Path(embench.ROOT) / "agents/generated/runs" / evaluation_id)
        except (OSError, ValueError, RuntimeError, KeyError):
            if not fatal:
                record["status"] = "infra_error"
                record["reason"] = "infra_error"
        finally:
            usage = _usage_summary(runs.run_dir(round_id))
            record["usage"] = usage
            if usage:
                total_calls += int(usage.get("calls") or 0)
                total_tokens += int(usage.get("total_tokens") or 0)
            _clean_heavy(runs.run_dir(round_id))
            manifest["rounds"].append(record)
            valid_reports = _valid_reports(manifest["rounds"], reports_by_round)
            if valid_reports:
                best = max(valid_reports, key=lambda item: _rank(reports_by_round.get(item["round"]) or {}))
                manifest["best_round"] = best["round"]
            _prune_rounds(manifest, track_dir)
            selected_round = record["round"]
            manifest_write()
        if fatal:
            stop_reason = "round_error"
            break
        if record["status"] == "passed" and args.mode == "repair":
            stop_reason = "passed"
            break

    if stop_reason is None:
        stop_reason = "max_rounds" if len(manifest["rounds"]) >= args.max_rounds else "budget_exhausted"
    manifest["stop_reason"] = stop_reason
    valid_reports = _valid_reports(manifest["rounds"], reports_by_round)
    if not valid_reports and not manifest["rounds"]:
        final_record = manifest["rounds"][-1] if manifest["rounds"] else None
        selected_status = (final_record or {}).get("status", "infra_error")
        selected_round = (final_record or {}).get("round")
        manifest["final"] = {
            "status": selected_status,
            "selected_round": selected_round,
            "reason": (final_record or {}).get("reason", "no completed rounds"),
        }
    else:
        if args.select == "last":
            final_record = manifest["rounds"][-1]
            selected_status = final_record.get("status", "infra_error")
            selected_round = final_record.get("round")
        elif valid_reports:
            best = max(valid_reports, key=lambda item: _rank(reports_by_round.get(item["round"]) or {}))
            final_record = best
            selected_status = final_record.get("status", "infra_error")
            selected_round = final_record.get("round")
            manifest["best_round"] = selected_round
        else:
            final_record = manifest["rounds"][-1] if manifest["rounds"] else None
            selected_status = (final_record or {}).get("status", "infra_error")
            selected_round = (final_record or {}).get("round")
        manifest["final"] = {
            "status": selected_status,
            "selected_round": selected_round,
            "reason": final_record.get("reason"),
        }
    manifest["usage_totals"] = {"calls": total_calls, "total_tokens": total_tokens}
    manifest_write()
    return {
        "track_id": track_id,
        "status": manifest["final"]["status"],
        "selected_round": selected_round,
        "result": str(track_dir / "repair.json"),
        "rounds": manifest["rounds"],
    }
