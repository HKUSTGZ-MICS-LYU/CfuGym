"""Host-side pre-stage initialization, `cfu-submit` UDS broker, and report finalizer."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import json
import os
import shutil
import socketserver
import threading
from typing import Any

import yaml

from agents.cfu_design_agent import graph
from agents.cfu_design_agent.benchmark import embench, embench_integrity
from agents.cfu_design_agent.flow import evaluations, gates as gates_mod, optimize as flow_optimize, outcome
from agents.cfu_design_agent.runtime import (
    coding_tools,
    commands as commands_mod,
    cost_budget,
    dependencies,
    effects,
    llm_config as llm_config_mod,
    provenance,
    request_usage,
    source_visibility,
    stage_services,
    tools,
)
from agents.cfu_design_agent.stages import review as review_stage
from agents.cfu_design_agent.stages.implement import intrinsics
from agents.cfu_design_agent.stages.verify import parallel, soc, software
from agents.cfu_design_agent.state import CfuDesignState

from . import sandbox as sandbox_mod


ALLOWED_DATAPATH_KEYS = frozenset({"vlen", "xlen", "regDepth", "scalarRegDepth"})
ALLOWED_MEMORY_KEYS = frozenset({"load", "store", "outstanding", "advanced", "burst"})


def _design_filenames(hw_lang: str) -> tuple[str, ...]:
    lang = tools.normalize_hw_lang(hw_lang) or "spinal"
    if lang == "verilog":
        return ("AgentCfuVerilog.v",)
    if lang == "amaranth":
        return ("AgentCfuAmaranth.py",)
    return ("AgentCfu.scala", "AgentCfuFiber.scala")


def parse_cfu_config(config_path: Path) -> dict[str, Any]:
    """Validate optional `workspace/cfu_config.yaml` strictly for datapath/memory flags."""
    if not config_path.is_file():
        return {}
    if config_path.is_symlink():
        raise ValueError("cfu_config.yaml must not be a symlink")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8", errors="replace"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("cfu_config.yaml must be a YAML mapping")
    unknown_top = set(raw) - {"datapath", "memory"}
    if unknown_top:
        raise ValueError(f"cfu_config.yaml contains unsupported top-level keys: {sorted(unknown_top)}")

    sanitized: dict[str, Any] = {}
    if "datapath" in raw:
        dp = raw["datapath"]
        if not isinstance(dp, dict):
            raise ValueError("cfu_config.yaml `datapath` must be a mapping")
        bad = set(dp) - ALLOWED_DATAPATH_KEYS
        if bad:
            raise ValueError(f"cfu_config.yaml unsupported datapath keys: {sorted(bad)}")
        clean_dp: dict[str, int] = {}
        for k, v in dp.items():
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"cfu_config.yaml datapath.{k} must be a positive integer")
            clean_dp[k] = v
        sanitized["datapath"] = clean_dp

    if "memory" in raw:
        mem = raw["memory"]
        if not isinstance(mem, dict):
            raise ValueError("cfu_config.yaml `memory` must be a mapping")
        bad = set(mem) - ALLOWED_MEMORY_KEYS
        if bad:
            raise ValueError(f"cfu_config.yaml unsupported memory keys: {sorted(bad)}")
        clean_mem: dict[str, bool] = {}
        for k, v in mem.items():
            if not isinstance(v, bool):
                raise ValueError(f"cfu_config.yaml memory.{k} must be a boolean")
            clean_mem[k] = v
        sanitized["memory"] = clean_mem

    return sanitized


def init_host_run(
    *,
    workdir: Path,
    run_id: str,
    benchmark: str,
    llm_config_name: str,
    external_agent: str,
    out_dir: str = "agents/generated",
    visibility: str = "standard",
    hw_lang: str = "spinal",
    max_iters: int = 5,
    max_submissions: int | None = None,
    cost_backend: str = "yosys",
    fpga_part: str = "xc7a200tsbg484-1",
    target_frequency_mhz: float = 100.0,
    validation_mode: str = "serial",
    max_yosys_cells: int = 100000,
    eda_timeout: int = 3600,
    vivado_threads: int = 4,
    profile_cache: str = "on",
    ir_features: str = "off",
    loop: bool = False,
    loop_objective: str = "pareto",
    loop_rounds: int = 0,
    dry_run: bool = False,
    run_commands: bool = True,
) -> CfuDesignState:
    """Initialize an authoritative Host run directory via CfuGym's 0-LLM prefix."""
    workdir = Path(workdir).resolve()
    suite = embench.benchmark_suite(benchmark, workdir)
    effective_max_iters = int(max_submissions) if max_submissions is not None else (
        int(max_iters) + (int(loop_rounds) if loop else 0)
    )
    effective_max_iters = max(1, effective_max_iters)

    llm_cfg = llm_config_mod.effective_config(workdir, llm_config_name)

    initial_state: CfuDesignState = {
        "task": f"Accelerate the {suite} benchmark {benchmark} with a CFU.",
        "input_kind": "embench",
        "input_mode": "embench",
        "benchmark_name": benchmark,
        "workdir": str(workdir),
        "out_dir": out_dir,
        "run_id": run_id,
        "model": str(llm_cfg.get("model") or ""),
        "llm_config": llm_config_name,
        "dry_run": bool(dry_run),
        "apply_patch": True,
        "run_commands": bool(run_commands) and not bool(dry_run),
        "agent_tools": False,
        "profile_cache": profile_cache,
        "ir_features": ir_features,
        "llvm_ir": ir_features != "off",
        "require_conformance": False,
        "conformance_mode": "off",
        "conformance_promote": False,
        "max_conformance_runs": 0,
        "isa_contract": False,
        "loop_optimize": bool(loop),
        "loop_objective": loop_objective,
        "loop_policy": "explore",
        "loop_patience": max(1, int(loop_rounds or 2)),
        "max_evals": effective_max_iters + 4,
        "visibility": visibility,
        "hw_lang": hw_lang,
        "max_iters": effective_max_iters,
        "max_preverify_repairs": 0,
        "max_answer_repairs": 0,
        "cost_backend": cost_backend,
        "fpga_part": fpga_part,
        "target_frequency_mhz": float(target_frequency_mhz),
        "eda_timeout": int(eda_timeout),
        "vivado_threads": int(vivado_threads),
        "validation_mode": validation_mode,
        "max_yosys_cells": cost_budget.max_cells({"max_yosys_cells": max_yosys_cells}),
        "skip_sim": False,
        "skip_yosys": False,
        "skip_cost": False,
        "flow_version": 2,
    }

    state = graph.run_profile_only(initial_state)
    state["profile_only"] = False
    state["stopped_at"] = ""
    state["isa_contract"] = False
    state["require_conformance"] = False
    state["conformance_mode"] = "off"
    state["implementation_design_type"] = "complete"
    state["gates"] = {
        **(state.get("gates") or {}),
        "analysis": {
            "ok": True,
            "skipped": False,
            "disabled": True,
            "reason": f"external_agent:{external_agent}",
        },
    }

    toolbox = stage_services._toolbox_for_stage(state, "validation")
    state["baseline_source_hashes"] = intrinsics._design_source_hashes(state, toolbox)
    state["input_fingerprints"] = dependencies.input_fingerprints(state)

    llm_request_meta = {
        "config": llm_config_name,
        "model": str(llm_cfg.get("model") or ""),
        "base_url": str(llm_cfg.get("base_url") or ""),
        "api_mode": str(llm_cfg.get("api_mode") or "auto"),
        "thinking": bool(llm_cfg.get("thinking", False)),
        "reasoning_effort": llm_cfg.get("reasoning_effort"),
        "max_output_tokens": llm_cfg.get("output_reserve_tokens"),
        "external_agent": external_agent,
    }
    policy = stage_services._policy(state)
    artifacts = stage_services._artifacts(state, policy)
    artifacts.set_manifest_metadata("load_context", "llm_request", llm_request_meta)
    state["llm_request"] = llm_request_meta
    return state


class _ThreadingUnixStreamServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


class VerifyBroker:
    """Host UDS broker exposing `cfu-submit` and calling CfuGym's official validation stages."""

    def __init__(
        self,
        *,
        state: CfuDesignState,
        sandbox_layout: sandbox_mod.SandboxLayout,
        listen_sock: Path,
        max_submissions: int,
        loop: bool = False,
        loop_objective: str = "pareto",
    ) -> None:
        self.state: CfuDesignState = deepcopy(state)
        self.layout = sandbox_layout
        self.listen_sock = Path(listen_sock)
        self.max_submissions = max(1, int(max_submissions))
        self.loop = bool(loop)
        self.loop_objective = str(loop_objective or "pareto")
        self.allow_submit: bool = True
        self.completed_event = threading.Event()
        self._lock = threading.Lock()
        self._server: _ThreadingUnixStreamServer | None = None
        self._thread: threading.Thread | None = None
        self.submissions: list[dict[str, Any]] = []
        self.best_passing: dict[str, Any] | None = None
        self._hw_check_count: int = 0

    @property
    def workdir(self) -> Path:
        return Path(self.state["workdir"]).resolve()

    @property
    def run_root(self) -> str:
        return str(self.state["run_root"])

    @property
    def benchmark(self) -> str:
        return str(self.state.get("benchmark_name") or "")

    @property
    def hw_lang(self) -> str:
        return tools.normalize_hw_lang(self.state.get("hw_lang")) or "spinal"

    def _sync_hw_deliverables(self, target_state: dict[str, Any] | None = None) -> list[str]:
        """Copy allowed HW deliverables + cfu_config.yaml from sandbox to Host workspace."""
        errors: list[str] = []
        host_ws = self.workdir / self.run_root / "workspace"
        sb_ws = self.layout.workspace_dir
        state_obj = self.state if target_state is None else target_state

        hw_names = _design_filenames(self.hw_lang)
        host_design = host_ws / "design"
        sb_design = sb_ws / "design"
        host_design.mkdir(parents=True, exist_ok=True)
        for fname in hw_names:
            src = sb_design / fname
            if not src.is_file() or src.is_symlink():
                errors.append(f"missing or symlinked hardware deliverable: workspace/design/{fname}")
                continue
            text = src.read_text(encoding="utf-8", errors="replace")
            if not text.strip():
                errors.append(f"empty hardware deliverable: workspace/design/{fname}")
                continue
            (host_design / fname).write_text(text, encoding="utf-8")

        cfg_path = sb_ws / "cfu_config.yaml"
        try:
            state_obj["isa_spec"] = parse_cfu_config(cfg_path)
        except (ValueError, yaml.YAMLError) as exc:
            errors.append(str(exc))
        return errors

    def _sync_deliverables(self) -> tuple[list[str], list[str]]:
        """Copy allowed deliverables from sandbox to Host workspace and restore verifier."""
        warnings: list[str] = []
        errors: list[str] = self._sync_hw_deliverables()
        host_ws = self.workdir / self.run_root / "workspace"
        sb_ws = self.layout.workspace_dir

        # 3. Software deliverables with authoritative verify_benchmark splicing
        ref_src = self.workdir / embench.config_workspace(self.run_root, self.benchmark, "reference") / "src"
        host_cfu = self.workdir / embench.config_workspace(self.run_root, self.benchmark, "cfu")
        sb_cfu = sb_ws / f"embench_{self.benchmark}" / "cfu"
        if not (sb_cfu / "src").is_dir():
            errors.append(f"missing software directory: workspace/embench_{self.benchmark}/cfu/src")
            return warnings, errors

        expected_c = {p.name: p for p in sorted(ref_src.glob("*.c"))}
        actual_c = {p.name: p for p in sorted((sb_cfu / "src").glob("*.c")) if not p.is_symlink()}
        extra_c = set(actual_c) - set(expected_c)
        if extra_c:
            errors.append(f"unknown C files in cfu/src (not allowed by Embench integrity): {sorted(extra_c)}")
        for cname, ref_path in expected_c.items():
            sb_path = actual_c.get(cname)
            if sb_path is None:
                errors.append(f"missing benchmark C source: workspace/embench_{self.benchmark}/cfu/src/{cname}")
                continue
            cand_text = sb_path.read_text(encoding="utf-8", errors="replace")
            ref_text = ref_path.read_text(encoding="utf-8", errors="replace")
            try:
                spliced = sandbox_mod.splice_verifier_from_reference(cand_text, ref_text)
            except ValueError as exc:
                errors.append(f"{cname}: {exc}")
                continue
            (host_cfu / "src" / cname).write_text(spliced, encoding="utf-8")

        # Warn if sandbox modified protected support/board/main files (they are ignored on Host)
        for rel_check in ("embench_main.c",):
            sb_p = sb_cfu / rel_check
            host_p = host_cfu / rel_check
            if sb_p.is_file() and host_p.is_file() and sb_p.read_bytes() != host_p.read_bytes():
                warnings.append(f"ignored edits to protected harness file {rel_check}")

        sb_hdr = sb_cfu / "include" / "cfu_intrinsics.h"
        if sb_hdr.is_file() and not sb_hdr.is_symlink():
            (host_cfu / "include").mkdir(parents=True, exist_ok=True)
            (host_cfu / "include" / "cfu_intrinsics.h").write_text(
                sb_hdr.read_text(encoding="utf-8", errors="replace"),
                encoding="utf-8",
            )

        return warnings, errors

    def _clear_ladder_gates(self) -> None:
        gates = dict(self.state.get("gates") or {})
        for rung in ("hw_build", "sw_build", "sim", "cost", "validation_pair"):
            gates.pop(rung, None)
        self.state["gates"] = gates
        self.state["errors"] = []

    def _snapshot_incumbent(self, sub_idx: int) -> Path:
        snap_dir = self.workdir / self.run_root / "12_review" / "candidates" / f"sub_{sub_idx:03d}"
        if snap_dir.exists():
            shutil.rmtree(snap_dir)
        (snap_dir / "workspace" / "design").mkdir(parents=True, exist_ok=True)
        host_ws = self.workdir / self.run_root / "workspace"
        for fname in _design_filenames(self.hw_lang):
            src = host_ws / "design" / fname
            if src.is_file():
                shutil.copy2(src, snap_dir / "workspace" / "design" / fname)
        host_cfu = self.workdir / embench.config_workspace(self.run_root, self.benchmark, "cfu")
        shutil.copytree(host_cfu, snap_dir / "workspace" / f"embench_{self.benchmark}" / "cfu", dirs_exist_ok=True)
        for rel in ("10_validation/sim.yaml", "10_validation/embench.yaml", "11_cost/result.yaml"):
            src = self.workdir / self.run_root / rel
            if src.is_file():
                dst = snap_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        return snap_dir

    def _restore_incumbent(self, winner: dict[str, Any]) -> None:
        snap_dir = Path(winner["snapshot_dir"])
        host_ws = self.workdir / self.run_root / "workspace"
        for fname in _design_filenames(self.hw_lang):
            src = snap_dir / "workspace" / "design" / fname
            if src.is_file():
                shutil.copy2(src, host_ws / "design" / fname)
        host_cfu = self.workdir / embench.config_workspace(self.run_root, self.benchmark, "cfu")
        shutil.copytree(snap_dir / "workspace" / f"embench_{self.benchmark}" / "cfu", host_cfu, dirs_exist_ok=True)
        for rel in ("10_validation/sim.yaml", "10_validation/embench.yaml", "11_cost/result.yaml"):
            src = snap_dir / rel
            if src.is_file():
                dst = self.workdir / self.run_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        # Delivery rolls back the candidate, not the submission ledger.
        ledger = {key: self.state[key] for key in ('verify_submissions', 'repairs_used',
                  'optimization_rounds', 'best_candidate') if key in self.state}
        self.state = deepcopy(winner["state"])
        self.state.update(ledger)
        self.state["input_fingerprints"] = dependencies.input_fingerprints(self.state)
        gates = dict(self.state.get("gates") or {})
        gates["review"] = {
            **(gates.get("review") or {}),
            "ok": True,
            "restored_delivery": winner["round"],
        }
        self.state["gates"] = gates

    def _round_entry(self, sub_idx: int, note: str, all_passed: bool) -> dict[str, Any]:
        sim_gate = (self.state.get("gates") or {}).get("sim") or {}
        cost_metric = flow_optimize._cost_metric(self.state) if all_passed else {}
        speedup_x100 = int(sim_gate.get("speedup_x100") or 0) if all_passed else None
        entry = {
            "round": sub_idx - 1,
            "submission_index": sub_idx,
            "target": "external_agent",
            "source": "external_agent",
            "reason": note or f"submission {sub_idx}",
            "measured": bool(sim_gate.get("timing_ok")),
            "validated": bool(all_passed),
            "improved": False,
            "reference_cycles": sim_gate.get("reference_cycles"),
            "cfu_cycles": sim_gate.get("cfu_cycles"),
            "speedup_x100": speedup_x100,
            "cost": cost_metric,
        }
        if all_passed:
            prior = self.state.get('optimization_rounds') or []
            entry['improved'] = flow_optimize._round_improved(entry, flow_optimize._best_round(prior))
            selected = flow_optimize.select_round([*prior, entry], self.loop_objective)
            entry['improved'] = selected is entry
        return entry

    def _write_optimization_ledger(self) -> None:
        rounds = list(self.state.get("optimization_rounds") or [])
        if not self.loop and len(rounds) <= 1:
            return
        best = flow_optimize.select_round(rounds, self.loop_objective) if rounds else None
        best_round = (best or {}).get("round")
        if self.best_passing is not None:
            best_round = self.best_passing["round"]
        artifacts = stage_services._artifacts_for_stage(self.state, "review")
        artifacts.write_yaml(
            "review",
            "12_review/optimization_rounds.yaml",
            {
                "rounds": rounds,
                "best_round": best_round,
                "final_round": rounds[-1]["round"] if rounds else None,
                "delivered_round": best_round if best_round is not None else (rounds[-1]["round"] if rounds else 0),
                "status": "complete" if self.best_passing is not None else "failed",
            },
            status="produced",
        )

    def _extract_metrics(self) -> dict[str, Any]:
        gates = self.state.get("gates") or {}
        sim = gates.get("sim") or {}
        cost = gates.get("cost") or {}
        speedup_x100 = sim.get("speedup_x100")
        out: dict[str, Any] = {
            "reference_cycles": sim.get("reference_cycles"),
            "cfu_cycles": sim.get("cfu_cycles"),
            "speedup_x100": speedup_x100,
            "speedup": round(speedup_x100 / 100.0, 2) if isinstance(speedup_x100, int) and speedup_x100 > 0 else None,
        }
        if isinstance(cost.get("metrics"), dict) and cost["metrics"].get("cells") is not None:
            out["yosys_cells"] = cost["metrics"]["cells"]
        ppa_data = cost.get("ppa") or {}
        cfu_area = ((ppa_data.get("cfu") or {}).get("area") or {}) if isinstance(ppa_data, dict) else {}
        if cfu_area.get("lut") is not None:
            out["vivado_cfu_lut"] = cfu_area.get("lut")
            out["vivado_cfu_ff"] = cfu_area.get("ff")
        wns = (((ppa_data.get("timing") or {}) if isinstance(ppa_data, dict) else {}) or {}).get("wns_ns")
        if wns is not None:
            out["vivado_cfu_wns"] = wns
        return {k: v for k, v in out.items() if v is not None}

    def _masked_log_excerpts(self, results: list[dict[str, Any]]) -> list[str]:
        excerpts: list[str] = []
        for item in results[-3:]:
            if not isinstance(item, dict) or item.get("returncode") == 0:
                continue
            tail = "\n".join(str(item.get(k) or "") for k in ("stderr_tail", "stdout_tail") if item.get(k))
            if not tail.strip():
                continue
            masked = source_visibility.mask_file_view(tail[-2500:], "validation.log")
            excerpts.append(f"[{item.get('rung', 'cmd')}] {masked}")
        return excerpts

    def _handle_check_hw(self) -> dict[str, Any]:
        """Run fast Host HW elaboration/lint without consuming a `cfu-submit` slot."""
        if not self.allow_submit:
            return {
                "ok": False,
                "status": "plan_phase_readonly",
                "message": "cfu-check-hw is disabled during the read-only planning turn.",
                "errors": ["cfu-check-hw is disabled during the planning turn"],
                "exit_code": 1,
            }

        check_state = deepcopy(self.state)
        errors = self._sync_hw_deliverables(check_state)
        if errors:
            return {
                "ok": False,
                "status": "failed",
                "errors": errors,
                "exit_code": 1,
            }

        self._hw_check_count += 1
        out_dir = f"{self.run_root}/workspace/checks/hw/attempt_{self._hw_check_count:03d}"
        toolbox = stage_services._toolbox_for_stage(check_state, "implementation")
        results: list[dict[str, Any]] = []
        rtl_source: Path | None = None

        if self.hw_lang == "spinal":
            gen_cmds = commands_mod.agent_cfu_cost_commands(check_state, out_dir=out_dir)
            for argv in gen_cmds:
                res = effects.run_command(
                    check_state, toolbox, argv, stage="implementation", rung="hw_check",
                    command_id="cfu_check_agent", timeout=1800, mutate=True,
                )
                results.append(res)
                if res.get("returncode") not in (0, None):
                    errors.append(f"GenAgentCfu elaboration failed (rc={res.get('returncode')})")
                    break
            candidate_v = self.workdir / out_dir / "AgentCfu.v"
            if not errors and candidate_v.is_file():
                rtl_source = candidate_v
            elif not errors:
                v_files = sorted((self.workdir / out_dir).glob("*.v"))
                if v_files:
                    rtl_source = v_files[0]
        else:
            if self.hw_lang == "amaranth":
                emitted = coding_tools.run_amaranth_emit(check_state, toolbox, stage="implementation", rung="hw_check")
                if emitted is not None:
                    results.append(emitted)
                    if emitted.get("returncode") not in (0, None):
                        errors.append(f"Amaranth Verilog emission failed (rc={emitted.get('returncode')})")
            verilog_rel = commands_mod.agent_cfu_verilog_overlay_path(check_state)
            verilog_path = (self.workdir / verilog_rel) if verilog_rel else None
            if not errors and verilog_path is not None and verilog_path.is_file():
                lint_results = coding_tools.run_verilog_lint(
                    check_state, toolbox, verilog_path, stage="implementation", rung="hw_check"
                )
                results.extend(lint_results)
                failed = next((item for item in lint_results if item.get("returncode") not in (0, None)), None)
                if failed is not None:
                    errors.append(f"Verilog lint failed (rc={failed.get('returncode')})")
                else:
                    rtl_source = verilog_path
            elif not errors:
                errors.append("missing AgentCfuVerilog.v for lint")

        ok = not errors and bool(results) and all(r.get("returncode") == 0 for r in results)
        verilog_rel_sb = ""
        if ok and rtl_source is not None and rtl_source.is_file():
            sb_check_dir = self.layout.workspace_dir / "checks"
            sb_check_dir.mkdir(parents=True, exist_ok=True)
            sb_v = sb_check_dir / "AgentCfu.v"
            shutil.copy2(rtl_source, sb_v)
            verilog_rel_sb = "workspace/checks/AgentCfu.v"

        return {
            "ok": ok,
            "status": "passed" if ok else "failed",
            "message": "HW elaboration/lint passed (does not count toward cfu-submit quota)" if ok else "HW check failed",
            "verilog_path": verilog_rel_sb,
            "errors": errors,
            "log_excerpts": self._masked_log_excerpts(results),
            "exit_code": 0 if ok else 1,
        }

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        action = str(req.get("action") or "submit").strip().lower()
        note = str(req.get("note") or "").strip()
        with self._lock:
            if action not in {'check_hw', 'submit', 'finalize'}:
                return {'ok': False, 'status': 'invalid_action', 'exit_code': 1}
            if action == "check_hw":
                if self.completed_event.is_set():
                    return {'ok': False, 'status': 'session_closed', 'exit_code': 1}
                return self._handle_check_hw()
            if action == "finalize":
                if not self.loop:
                    return {
                        "ok": self.best_passing is not None,
                        "status": "complete" if self.best_passing is not None else "failed",
                        "message": "finalize is only active in --loop mode",
                        "exit_code": 0 if self.best_passing is not None else 1,
                    }
                self.completed_event.set()
                return {
                    "ok": self.best_passing is not None,
                    "status": "complete" if self.best_passing is not None else "failed",
                    "message": (
                        f"Loop session finalized; best passing round={self.best_passing['round']}"
                        if self.best_passing is not None
                        else "Loop session finalized with no passing candidate."
                    ),
                    "stop_session": True,
                    "exit_code": 0 if self.best_passing is not None else 1,
                }

            if action == "submit" and not self.allow_submit:
                used_now = int(self.state.get("verify_submissions", 0) or 0)
                return {
                    "ok": False,
                    "status": "plan_phase_readonly",
                    "message": "cfu-submit is disabled during the read-only planning turn; finish your plan first.",
                    "submission_index": used_now,
                    "max_submissions": self.max_submissions,
                    "remaining_submissions": max(0, self.max_submissions - used_now),
                    "errors": ["cfu-submit is disabled during the planning turn"],
                    "exit_code": 1,
                }

            used = int(self.state.get("verify_submissions", 0) or 0)
            if used >= self.max_submissions:
                return {
                    "ok": False,
                    "status": "budget_exhausted",
                    "submission_index": used,
                    "max_submissions": self.max_submissions,
                    "remaining_submissions": 0,
                    "errors": [f"SUBMISSION_BUDGET_EXHAUSTED ({used}/{self.max_submissions})"],
                    "exit_code": 2,
                }

            if self.completed_event.is_set():
                return {'ok': False, 'status': 'session_closed', 'exit_code': 1}
            sub_idx = used + 1
            self._clear_ladder_gates()
            warnings, sync_errors = self._sync_deliverables()
            if not sync_errors:
                integrity_errors = embench_integrity.validate_candidate(self.workdir, self.run_root, self.benchmark)
                sync_errors.extend(integrity_errors)

            if sync_errors:
                self.state["verify_submissions"] = sub_idx
                self.state["repairs_used"] = max(0, sub_idx - 1)
                self.state["errors"] = list(sync_errors)
                self.state["gates"]["hw_build"] = {
                    "ok": False,
                    "skipped": False,
                    "errors": list(sync_errors),
                    "terminal_reason": "deliverable_or_integrity_error",
                }
                masked_errors = [source_visibility.mask_file_view(e, "integrity.txt") for e in sync_errors]
                entry = self._round_entry(sub_idx, note, False)
                self.state["optimization_rounds"] = [*(self.state.get("optimization_rounds") or []), entry]
                self.submissions.append({"submission_index": sub_idx, "ok": False, "errors": masked_errors})
                remaining = max(0, self.max_submissions - sub_idx)
                return {
                    "ok": False,
                    "status": "failed",
                    "submission_index": sub_idx,
                    "max_submissions": self.max_submissions,
                    "remaining_submissions": remaining,
                    "warnings": warnings,
                    "gates": {"deliverables": {"ok": False, "reason": "deliverable_or_integrity_error"}},
                    "errors": masked_errors,
                    "exit_code": 1,
                }

            toolbox = stage_services._toolbox_for_stage(self.state, "validation")
            sw_targets = stage_services._software_targets(self.state, toolbox)
            hw_hash = intrinsics._hardware_candidate_hash(self.state, toolbox)
            sw_hash = intrinsics._software_candidate_hash(toolbox, sw_targets)
            isa_hash = intrinsics._isa_digest(self.state)

            self.state["implementation_design_type"] = "complete"
            self.state["iteration"] = sub_idx
            self.state["repairs_used"] = max(0, sub_idx - 1)
            self.state["optimization_round"] = sub_idx - 1
            self.state["repair_evidence_epoch"] = {"submission": sub_idx}
            self.state["evaluation_id"] = f"eval-{sub_idx:03d}"
            self.state["gates"] = {
                **(self.state.get("gates") or {}),
                "implementation_hw": {
                    "ok": True,
                    "skipped": False,
                    "candidate_hash": hw_hash,
                    "design_type": "complete",
                },
                "implementation_sw": {
                    "ok": True,
                    "skipped": False,
                    "candidate_hash": sw_hash,
                    "isa_hash": isa_hash,
                    "design_type": "complete",
                },
            }
            self.state["input_fingerprints"] = dependencies.input_fingerprints(self.state)

            # 1. Rung: hw_build (generate_soc increments verify_submissions by 1)
            soc_update = soc.generate_soc(self.state)
            self.state = outcome.merge_updates(self.state, soc_update)
            self.state["input_fingerprints"] = dependencies.input_fingerprints(self.state)

            # 2. Rung: sw_build
            hw_ok = bool((self.state.get("gates") or {}).get("hw_build", {}).get("ok"))
            if hw_ok:
                sw_update = software.build_sw(self.state)
                self.state = outcome.merge_updates(self.state, sw_update)
                self.state["input_fingerprints"] = dependencies.input_fingerprints(self.state)

            # 3. Rung: sim + cost
            sw_ok = bool((self.state.get("gates") or {}).get("sw_build", {}).get("ok"))
            if hw_ok and sw_ok:
                val_update = parallel.validate_candidate(self.state)
                self.state = outcome.merge_updates(self.state, val_update)
                self.state["input_fingerprints"] = dependencies.input_fingerprints(self.state)

            all_passed = gates_mod._is_complete(self.state)
            round_entry = self._round_entry(sub_idx, note, all_passed)
            self.state["optimization_rounds"] = [*(self.state.get("optimization_rounds") or []), round_entry]

            if all_passed:
                if self.best_passing is None or round_entry['improved']:
                    snap_dir = self._snapshot_incumbent(sub_idx)
                    self.best_passing = {
                        "round": round_entry["round"],
                        "submission_index": sub_idx,
                        "speedup_x100": round_entry.get("speedup_x100"),
                        "cost": round_entry.get("cost"),
                        "snapshot_dir": str(snap_dir),
                        "state": deepcopy(self.state),
                    }
                    self.state["best_candidate"] = {
                        "round": round_entry["round"],
                        "manifest": str(snap_dir.relative_to(self.workdir)),
                    }
            self._write_optimization_ledger()

            gates_summary: dict[str, dict[str, Any]] = {}
            for rung in ("hw_build", "sw_build", "sim", "cost"):
                gate = (self.state.get("gates") or {}).get(rung)
                if isinstance(gate, dict):
                    gates_summary[rung] = {
                        "ok": bool(gate.get("ok")),
                        "skipped": bool(gate.get("skipped")),
                        "terminal_reason": gate.get("terminal_reason") or gate.get("reason") or "",
                    }

            errors = [
                source_visibility.mask_file_view(str(e), "errors.txt")
                for e in (self.state.get("errors") or [])
            ]
            excerpts = self._masked_log_excerpts(
                [*(self.state.get("validation_results") or []), *(self.state.get("cost_results") or [])]
            )
            remaining = max(0, self.max_submissions - int(self.state.get("verify_submissions", sub_idx) or sub_idx))
            stop_session = bool(all_passed and not self.loop)
            if stop_session:
                self.completed_event.set()

            resp = {
                "ok": all_passed,
                "status": "passed" if all_passed else "failed",
                "submission_index": int(self.state.get("verify_submissions", sub_idx) or sub_idx),
                "max_submissions": self.max_submissions,
                "remaining_submissions": remaining,
                "warnings": warnings,
                "gates": gates_summary,
                "metrics": self._extract_metrics(),
                "errors": errors,
                "log_excerpts": excerpts,
                "stop_session": stop_session,
                "exit_code": 0 if all_passed else 1,
            }
            if self.loop and self.best_passing is not None:
                resp["incumbent"] = (
                    f"round {self.best_passing['round']} "
                    f"speedup_x100={self.best_passing.get('speedup_x100')} "
                    f"cost={self.best_passing.get('cost')}"
                )
            self.submissions.append({"submission_index": sub_idx, "ok": all_passed, "gates": gates_summary})
            return resp

    def finalize_host_run(self, *, exit_reason: str = "") -> CfuDesignState:
        """Restore winning loop incumbent if needed, sync RequestAudit usage, and write report.md."""
        with self._lock:
            if self.loop and self.best_passing is not None:
                # An unscored check_hw may have replaced the host overlay even
                # when the last numbered submission is still the winner.
                self._restore_incumbent(self.best_passing)
            self._write_optimization_ledger()

            run_dir = self.workdir / self.run_root
            audit_warnings: list[str] = []
            audit_usage = request_usage.load_request_usage(run_dir / "request_audit.jsonl", audit_warnings)
            if audit_usage:
                self.state["request_usage"] = audit_usage
                self.state["token_usage"] = {
                    "calls": int(audit_usage.get("calls") or 0),
                    "input": int(audit_usage.get("input_tokens") or 0),
                    "output": int(audit_usage.get("output_tokens") or 0),
                    "cached_input": int(audit_usage.get("cached_input_tokens") or 0),
                    "cached_usage_reported": 0 if (audit_usage.get("missing_by_field") or {}).get("cached_input_tokens") else 1,
                    "total": int(audit_usage.get("total_tokens") or 0),
                }
                known = audit_usage.get("known_usage") or {}
                self.state["token_usage_by_stage"] = {
                    "external_agent": {
                        "calls": int(audit_usage.get("calls") or 0),
                        "input": int(known.get("input_tokens") or 0),
                        "output": int(known.get("output_tokens") or 0),
                        "total": int(known.get("total_tokens") or 0),
                        "cached_input": int(known.get("cached_input_tokens") or 0),
                        "cached_usage_reported": 0 if (audit_usage.get("missing_by_field") or {}).get("cached_input_tokens") else 1,
                    }
                }

            all_passed = gates_mod._is_complete(self.state)
            if self.state.get("dry_run"):
                status = "planned"
                stopped_at = ""
                termination_reason = "PLANNED"
            elif all_passed:
                status = "complete"
                stopped_at = ""
                termination_reason = "ACCEPT"
            else:
                failed_rung = next(
                    (
                        rung
                        for rung in ("hw_build", "sw_build", "sim", "cost")
                        if isinstance((self.state.get("gates") or {}).get(rung), dict)
                        and not (self.state.get("gates") or {})[rung].get("ok")
                    ),
                    "implementation",
                )
                used = int(self.state.get("verify_submissions", 0) or 0)
                status = "failed"
                stopped_at = failed_rung
                if exit_reason in ("budget_exhausted", "timeout") or used >= self.max_submissions:
                    termination_reason = "BUDGET_EXHAUSTED"
                else:
                    termination_reason = "UNRECOVERABLE_FAILURE"

            self.state["status"] = status
            self.state["stopped_at"] = stopped_at
            self.state["termination_reason"] = termination_reason
            if exit_reason and exit_reason != "normal" and not all_passed:
                self.state["errors"] = [*(self.state.get("errors") or []), f"session terminated: {exit_reason}"]

            report_update = review_stage.final_report(self.state)
            self.state = outcome.merge_updates(self.state, report_update)
            return self.state

    def start(self) -> None:
        broker = self

        class _Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                raw = self.rfile.readline(1024 * 1024)
                if not raw:
                    return
                try:
                    req = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    resp = {"ok": False, "status": "error", "errors": [f"invalid JSON: {exc}"], "exit_code": 2}
                else:
                    if not isinstance(req, dict):
                        resp = {"ok": False, "status": "error", "errors": ["request must be JSON object"], "exit_code": 2}
                    else:
                        resp = broker.handle_request(req)
                self.wfile.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()

        self.listen_sock.parent.mkdir(parents=True, exist_ok=True)
        if self.listen_sock.exists():
            self.listen_sock.unlink()
        self._server = _ThreadingUnixStreamServer(str(self.listen_sock), _Handler)
        os.chmod(self.listen_sock, 0o600)
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except OSError:
                pass
            self._server = None
        if self.listen_sock.exists():
            try:
                self.listen_sock.unlink()
            except OSError:
                pass

    def __enter__(self) -> "VerifyBroker":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()
