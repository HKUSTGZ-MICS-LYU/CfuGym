"""The implementation stage's final audit of a submitted delivery.

The model chooses to submit; this function decides whether the submitted bytes
may enter the validation ladder. It lives beside the stage rather than inside it
so the stage module stays under its size budget and the audit itself is testable
without a model, a tool loop or a graph run.

Nothing here writes a Gate verdict: it answers "is this delivery admissible",
and the ladder's own rungs decide whether it is correct.
"""

from __future__ import annotations

from typing import Any

from ...runtime import commands, effects, stage_services
from ...runtime.policy import PolicyError
from ...state import CfuDesignState
from . import intrinsics, repair_scope


def check_conformance_syntax(state: CfuDesignState, toolbox: Any, oracle_session: Any,
                             header_path: str) -> dict[str, Any]:
    if oracle_session is None:
        return {
            "returncode": 1,
            "stderr_tail": (
                "check_conformance_syntax applies to a delivered YAML oracle; "
                "this run uses dev tests, so run_conformance compiles them instead"
            ),
        }
    _delivery, problems = oracle_session.current()
    if problems:
        return {"returncode": 1, "stderr_tail": "; ".join(problems)}
    argv = commands._conformance_syntax_command(state, header_path)
    return effects.run_command(state, toolbox, argv, stage="implementation",
                               rung="conformance_syntax", command_id="conformance_syntax",
                               timeout=120, mutate=True)


def audit_delivery(
    state: CfuDesignState,
    toolbox: Any,
    delivery: str,
    *,
    toolsets: list[Any],
    oracle_session: Any,
    hardware_targets: frozenset[str],
    software_targets: frozenset[str],
    need_hw: bool,
    need_sw: bool,
) -> tuple[bool, str]:
    """``(accepted, reason)``; the reason is what a rejected submission carries."""
    if not delivery.strip() or not toolsets:
        return False, "the delivery was empty"
    tools = toolsets[-1]
    if tools.repair_route and tools.repair_route["target"] in ("analysis", "contract"):
        return True, ""
    problems = stage_services.benchmark_integrity_problems(toolbox)
    if problems:
        return False, "benchmark integrity: " + "; ".join(problems)
    # Oracle staging may precede diagnosis; submitting a repair may not.
    if tools.diagnosis_required and not tools.hardware_session.diagnosis:
        return False, (
            "a repair round must file submit_repair_diagnosis before it can be submitted: "
            "state the observed failure, the root cause, the repair mapping and the "
            "regression risks, then submit again"
        )
    oracle_changed = bool(oracle_session is not None and oracle_session.changed)
    need_change = True
    if state.get("repair_scope") == "conformance":
        # A conformance-scope round may legitimately change only the test/oracle.
        need_change = bool(need_hw or need_sw or oracle_changed)
    hw_changed = repair_scope.changed_paths(
        toolbox, tools.hardware_session).intersection(hardware_targets)
    sw_changed = repair_scope.changed_paths(
        toolbox, tools.software_session).intersection(software_targets)
    if need_change and not hw_changed and not sw_changed and not oracle_changed:
        return False, (
            "no hardware target was edited and no software target was edited, so "
            "nothing is applied: call edit_hardware/edit_software on the approved "
            "targets with the SEARCH/REPLACE edits, then submit a summary"
        )
    if need_hw and not hw_changed:
        return False, (
            "the current failures are hardware-side but no hardware target was edited: "
            f"call edit_hardware on {', '.join(sorted(hardware_targets))} with the "
            "SEARCH/REPLACE edits, then submit a summary"
        )
    if need_sw and not sw_changed:
        return False, (
            "the current failures are software-side but no software target was edited: "
            f"call edit_software on {', '.join(sorted(software_targets))}, "
            "then submit a summary"
        )
    if oracle_session is not None:
        _delivery, delivery_errors = oracle_session.current()
        if delivery_errors:
            return False, (
                "conformance oracle is missing/stale/invalid: call write_conformance; "
                + "; ".join(delivery_errors)
            )
    if any(not (toolbox.workdir / path).is_file() for path in (*hw_changed, *sw_changed)):
        return False, "an edited target is missing from the run workspace"
    problems = stage_services.hardware_integrity_problems(state, toolbox)
    if problems:
        return False, "hardware integrity: " + "; ".join(problems)
    try:
        exercises, why = intrinsics._software_usage_check(
            state, toolbox, stage_services._software_targets(state, toolbox)
        )
    except (ValueError, PolicyError, OSError) as exc:
        return False, f"the CFU-usage check could not run: {exc}"
    if not exercises:
        return False, f"the accelerated path does not exercise the CFU: {why}"
    if hw_changed and getattr(tools, "check_elaboration", None) is not None:
        hw_check = tools.hardware_session.current_check()
        if hw_check is None:
            return False, (
                "hardware was edited without a passing local check on the current bytes: "
                "run check_hardware_elaboration (or build_soc) and fix any errors before submitting"
            )
        if hw_check.get("returncode") != 0:
            return False, (
                f"the latest hardware check on the current bytes failed (returncode={hw_check.get('returncode')}): "
                "fix the hardware error and re-run check_hardware_elaboration (or build_soc) before submitting"
            )
    if sw_changed and getattr(tools, "check_compile", None) is not None:
        sw_check = tools.software_session.current_check()
        if sw_check is None:
            return False, (
                "software was edited without a passing local compile check on the current bytes: "
                "run check_software_compile (or build_software) and fix any errors before submitting"
            )
        if sw_check.get("returncode") != 0:
            return False, (
                f"the latest software check on the current bytes failed (returncode={sw_check.get('returncode')}): "
                "fix the software error and re-run check_software_compile (or build_software) before submitting"
            )
    dev_tests_ws = getattr(tools, "dev_tests", None)
    if dev_tests_ws is not None and hw_changed:
        if not dev_tests_ws.runs:
            return False, (
                "dev-mode conformance requires at least one run_conformance execution after hardware edits: "
                "create/edit a test with add_conformance_test/edit_conformance_test and run "
                "run_conformance(test=...) before submitting"
            )
        last_hw_hash = getattr(tools, "last_conformance_hw_hash", "")
        has_budget = getattr(tools, "has_verification_budget", None)
        if (last_hw_hash and callable(has_budget) and has_budget("run_conformance")
                and last_hw_hash != tools.hardware_session.candidate_hash()):
            return False, (
                "hardware was edited after the last run_conformance execution and dev-test "
                "budget remains: re-run run_conformance(test=...) on the current hardware "
                "bytes before submitting"
            )
    return True, ""
