"""Policy-confined source inputs and transactional candidate snapshot/restore."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import os
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from ...flow import gates as flow_gates
from ...runtime import conformance_delivery, dependencies, provenance, stage_services, tools

RESTORE_KEYS = (
    "isa_spec", "isa_spec_text", "design_contract", "isa_revision", "isa_extension_base", "isa_added_symbols",
    "workload_analysis", "benchmark_project", "workload_spec", "design_files", "design_workspace",
    "hardware_plan", "software_plan", "implementation_hw_summary", "implementation_sw_summary",
    "conformance_delivery", "conformance_tests", "implementation_design_type",
    "implementation_unimplemented", "implementation_unverified",
)
DELIVERY_STATE_KEYS = (
    "input_fingerprints", "evaluation_id", "evaluation", "rtl_snapshot",
    "soc_flags", "changed_design_files", "changed_sw_files",
    "optimization_round", "repair_evidence_epoch",
)
_SUFFIXES = {".c", ".h", ".cpp", ".hpp", ".scala", ".v", ".sv", ".py", ".S", ".mk"}
ALIASES = {"07_analysis/workload_analysis.yaml": "analysis", "08_isa/cfu_isa.yaml": "isa",
           "08_isa/cfu_isa.md": "isa", "08_isa/validation.yaml": "isa",
           "09_implementation/hw_plan.md": "implementation", "09_implementation/sw_plan.md": "implementation"}
DELIVERY_ALIASES = {
    "10_validation/embench.yaml": "validation",
    "10_validation/sim.yaml": "validation",
    "11_cost/result.yaml": "cost",
}


def derived_paths(state: dict[str, Any]) -> set[str]:
    """Generated build outputs inside workspace/ that are not authored source inputs.

    In Amaranth mode ``emit_agent_cfu_amaranth.py`` compiles the authored
    ``AgentCfuAmaranth.py`` into ``workspace/design/AgentCfuVerilog.v``; that
    emitted Verilog can be tens of megabytes for unrolled bit-level circuits and
    must never be snapshotted as a source input (though any stale copy is
    removed when restoring an earlier candidate).
    """
    run_root = str(state.get("run_root", "") or "").rstrip("/")
    if not run_root:
        return set()
    if tools.normalize_hw_lang(state.get("hw_lang")) == "amaranth":
        return {tools.design_workspace_rel(run_root, "AgentCfuVerilog.v")}
    return set()


def _snapshot_alias_map(state, toolbox, artifacts, prefix, alias_map, subdir, kind):
    records = []
    for relative, stage in alias_map.items():
        source = f"{state['run_root']}/{relative}"
        path = conformance_delivery._safe_path(toolbox, source)
        if not path.is_file():
            continue
        content = path.read_text(encoding="utf-8")
        ref = artifacts.write_text("review", f"{prefix}/{subdir}/{Path(relative).name}", content,
                                   inputs=[source], kind=kind)
        records.append({"relative": relative, "stage": stage, "snapshot": ref["immutable_path"],
                        "sha256": ref["sha256"]})
    return records


def snapshot_aliases(state, toolbox, artifacts, prefix):
    return _snapshot_alias_map(state, toolbox, artifacts, prefix, ALIASES, "context", "validated_context")


def snapshot_delivery_aliases(state, toolbox, artifacts, prefix):
    return _snapshot_alias_map(state, toolbox, artifacts, prefix, DELIVERY_ALIASES, "delivery", "validated_delivery")


def _safe_workspace_product_path(workdir: Path, run_root: str, rel: str) -> Path:
    """Confine host-owned compiled products (ELF/ASM/RTL) to this run's workspace."""
    root = workdir.resolve()
    prefix = f"{run_root.rstrip('/')}/workspace/"
    if (not run_root or not isinstance(rel, str) or not rel.startswith(prefix)
            or PurePosixPath(rel).as_posix() != rel or ".." in PurePosixPath(rel).parts):
        raise ValueError(f"compiled product is outside the run workspace: {rel}")
    full = root / rel
    for part in (full, *full.parents):
        if part == root:
            break
        if part.is_symlink():
            raise ValueError(f"compiled product contains a symlink: {rel}")
    if not full.resolve().is_relative_to(root):
        raise ValueError(f"compiled product escapes workdir: {rel}")
    return full


def snapshot_compiled_products(state: dict[str, Any], artifacts: Any, prefix: str) -> list[dict[str, str]]:
    """Preserve compiled ELF/ASM/RTL products referenced by simulation provenance."""
    run_root = str(state.get("run_root", "") or "").rstrip("/")
    if not run_root:
        return []
    workdir = Path(state.get("workdir", ".")).resolve()
    records = []
    for kind, info in sorted(provenance.compiled_products(state).items()):
        target = str(info.get("path") or "")
        expected_sha = str(info.get("sha256") or "")
        if not target or not expected_sha:
            continue
        full = _safe_workspace_product_path(workdir, run_root, target)
        data = full.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_sha:
            raise ValueError(f"compiled product changed during snapshot: {target}")
        ref = artifacts.write_bytes(
            "review", f"{prefix}/products/{kind}.snapshot", data,
            inputs=[target], kind="validated_product",
        )
        records.append({
            "kind": kind, "target": target,
            "snapshot": ref["immutable_path"], "sha256": ref["sha256"],
        })
    return records


def input_paths(state: dict[str, Any], toolbox: Any) -> list[str]:
    paths = set(state.get("design_files") or [])
    paths.update(path for path, _ in stage_services._software_targets(state, toolbox))
    workspace = Path(toolbox.workdir) / state.get("run_root", "") / "workspace"
    if workspace.is_dir():
        for root, dirs, files in os.walk(workspace):
            dirs[:] = [name for name in dirs if name not in {"build", "target", ".git", "soc", "checks"}]
            for name in files:
                path = Path(root) / name
                rel = path.relative_to(toolbox.workdir).as_posix()
                if (path.suffix in _SUFFIXES or name == "Makefile") and toolbox.is_read_allowed(rel) and toolbox.is_write_allowed(rel):
                    paths.add(rel)
    header = (state.get("gates", {}).get("implementation_sw") or {}).get("intrinsics_header")
    if header:
        paths.add(header)
    if state.get("run_root"):
        paths.update(path for path in conformance_delivery.delivery_paths(state).values()
                     if (Path(toolbox.workdir) / path).is_file())
    paths.difference_update(derived_paths(state))
    for path in paths:
        conformance_delivery._safe_path(toolbox, path, write=True)
    return sorted(paths)


def _load_verified_manifest(
    state: dict[str, Any], toolbox: Any, candidate: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, bytes | None]]:
    manifest_path = str(candidate.get("manifest") or "")
    full = conformance_delivery._safe_path(toolbox, manifest_path)
    raw = full.read_bytes()
    if not candidate.get("sha256") or hashlib.sha256(raw).hexdigest() != candidate["sha256"]:
        raise ValueError("candidate manifest hash is missing or mismatched")
    manifest = yaml.safe_load(raw)
    if not isinstance(manifest, dict) or manifest.get("round") != candidate.get("round"):
        raise ValueError("candidate manifest round is mismatched")
    saved = manifest.get("restore_state")
    if not isinstance(saved, dict):
        raise ValueError("legacy candidate has no restorable state; choose current or start a new run")
    if candidate.get("files") != manifest.get("files"):
        raise ValueError("candidate source inventory is mismatched")
    allowed_root = f"{state.get('run_root', '')}/workspace/"
    formal = set(conformance_delivery.delivery_paths(state).values())
    desired: dict[str, bytes | None] = {}
    for record in manifest.get("files") or []:
        source = str(record.get("source") or "")
        if not source.startswith(allowed_root) and source not in formal:
            raise ValueError(f"candidate source is not a run-workspace input: {source}")
        conformance_delivery._safe_path(toolbox, source, write=True)
        snapshot = conformance_delivery._safe_path(toolbox, str(record.get("snapshot") or ""))
        data = snapshot.read_bytes()
        if hashlib.sha256(data).hexdigest() != record.get("sha256"):
            raise ValueError(f"candidate source hash mismatched: {source}")
        desired[source] = data
    # Remove new text dependencies introduced by a later experiment, plus stale
    # derived outputs (such as Amaranth's emitted AgentCfuVerilog.v) and fixed
    # oracle paths that the restored candidate did not have.
    current_paths = set(input_paths(state, toolbox)) | derived_paths(state) | formal
    for path in current_paths - desired.keys():
        desired[path] = None
    return manifest, desired


def _prepare_aliases(
    state: dict[str, Any], toolbox: Any, records: list[dict[str, Any]],
    allowed_map: dict[str, str], label: str,
) -> list[tuple[str, str, bytes, Any, dict[str, bytes | None]]]:
    prepared = []
    for record in records or []:
        relative, stage = record.get("relative"), record.get("stage")
        if allowed_map.get(relative) != stage:
            raise ValueError(f"candidate {label} alias is outside its fixed stage paths")
        snapshot = conformance_delivery._safe_path(toolbox, str(record.get("snapshot") or ""))
        data = snapshot.read_bytes()
        if hashlib.sha256(data).hexdigest() != record.get("sha256"):
            raise ValueError(f"candidate {label} hash mismatched: {relative}")
        alias_box = stage_services._toolbox_for_stage(state, stage)
        source = f"{state['run_root']}/{relative}"
        previous = conformance_delivery._snapshot(alias_box, {source: source}, write=True)
        prepared.append((relative, stage, data, alias_box, previous))
    return prepared


def restore_parent(state: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Restore only verified text inputs, never reuse a parent's passing build gates."""
    if state.get("dry_run") or not state.get("apply_patch"):
        raise ValueError("restoring an exploration parent requires patch application")
    toolbox = stage_services._toolbox_for_stage(state, "implementation")
    manifest, desired = _load_verified_manifest(state, toolbox, candidate)
    saved = manifest["restore_state"]
    aliases = _prepare_aliases(state, toolbox, manifest.get("aliases") or [], ALIASES, "context")
    before = conformance_delivery._snapshot(toolbox, {path: path for path in desired}, write=True)
    try:
        conformance_delivery._restore(toolbox, desired)
        for relative, stage, data, _box, _previous in aliases:
            stage_services._artifacts_for_stage(state, stage).write_text(
                stage, relative, data.decode("utf-8"), kind="restored_candidate_context")
    except Exception:
        conformance_delivery._restore(toolbox, before)
        for _relative, _stage, _data, alias_box, previous in aliases:
            conformance_delivery._restore(alias_box, previous)
        raise
    update = {key: deepcopy(saved[key]) for key in RESTORE_KEYS if key in saved}
    preserved = {"load_context", "workload_spec", "prepare_benchmark", "profile", "hotspot", "ir", "analysis", "isa"}
    update.update(
        gates={key: deepcopy(value) for key, value in (manifest.get("gates") or {}).items() if key in preserved},
        input_fingerprints={}, isa_draft={}, evaluation_id="", evaluation={}, rtl_snapshot={}, flow_memory={}, stopped_at="",
        repair_scope="", repair_route={}, repair_entry={}, changed_design_files=[], changed_sw_files=[],
        repair_evidence_epoch={key: len(state.get(key) or []) for key in (
            "validation_results", "cost_results", "hw_attempts", "sw_attempts", "conformance_attempts")},
    )
    return update


def _restore_product_bytes(files: list[tuple[Path, bytes | None]]) -> None:
    for full, data in files:
        if data is None:
            if full.exists():
                full.unlink()
        else:
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_bytes(data)


def restore_delivered_candidate(state: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Restore a previously validated incumbent for terminal delivery and prove its hashes.

    Unlike ``restore_parent`` (which clears build/sim/cost gates before a new
    edit), terminal fallback delivery restores the incumbent's verified sources,
    context/validation/cost artifacts, compiled products and passing gates, then
    re-checks ``completed_gate_inputs``, ``_is_complete``, and simulation
    provenance against the restored bytes on disk. Any mismatch rolls back all
    files and raises ``ValueError``.
    """
    if state.get("dry_run") or not state.get("apply_patch"):
        raise ValueError("restoring a delivered candidate requires patch application")
    toolbox = stage_services._toolbox_for_stage(state, "implementation")
    manifest, desired = _load_verified_manifest(state, toolbox, candidate)
    saved = manifest["restore_state"]
    delivery = manifest.get("delivery_state")
    if not isinstance(delivery, dict):
        raise ValueError("candidate snapshot has no delivery state for terminal rollback")
    aliases = _prepare_aliases(state, toolbox, manifest.get("aliases") or [], ALIASES, "context")
    delivery_aliases = _prepare_aliases(
        state, toolbox, manifest.get("delivery_aliases") or [], DELIVERY_ALIASES, "delivery"
    )
    workdir = Path(state.get("workdir", ".")).resolve()
    run_root = str(state.get("run_root", "") or "").rstrip("/")
    products: list[tuple[Path, bytes]] = []
    before_products: list[tuple[Path, bytes | None]] = []
    for record in manifest.get("compiled_products") or []:
        target = str(record.get("target") or "")
        full = _safe_workspace_product_path(workdir, run_root, target)
        snapshot = conformance_delivery._safe_path(toolbox, str(record.get("snapshot") or ""))
        data = snapshot.read_bytes()
        if hashlib.sha256(data).hexdigest() != record.get("sha256"):
            raise ValueError(f"candidate compiled product hash mismatched: {target}")
        before_products.append((full, full.read_bytes() if full.is_file() else None))
        products.append((full, data))

    before = conformance_delivery._snapshot(toolbox, {path: path for path in desired}, write=True)
    all_aliases = [*aliases, *delivery_aliases]
    try:
        conformance_delivery._restore(toolbox, desired)
        for relative, stage, data, _box, _previous in aliases:
            stage_services._artifacts_for_stage(state, stage).write_text(
                stage, relative, data.decode("utf-8"), kind="restored_candidate_context")
        for relative, stage, data, _box, _previous in delivery_aliases:
            stage_services._artifacts_for_stage(state, stage).write_text(
                stage, relative, data.decode("utf-8"), kind="restored_candidate_delivery")
        _restore_product_bytes(products)

        update: dict[str, Any] = {key: deepcopy(saved[key]) for key in RESTORE_KEYS if key in saved}
        update.update({key: deepcopy(delivery[key]) for key in DELIVERY_STATE_KEYS if key in delivery})
        # Before the first repair this key is absent, which candidate_provenance
        # stamps as {}. Never inherit the failed exploration's later epoch.
        update.setdefault("repair_evidence_epoch", {})
        restored_gates = {
            key: deepcopy(value)
            for key, value in (manifest.get("gates") or {}).items()
            if key != "review"
        }
        update.update(
            gates=restored_gates,
            isa_draft={}, flow_memory={}, stopped_at="",
            repair_scope="", repair_route={}, repair_entry={},
        )
        verified = {**state, **update}
        if verified.get("input_fingerprints"):
            dependencies.completed_gate_inputs(verified)
        if not flow_gates._is_complete(verified):
            raise ValueError("restored candidate does not satisfy required completion gates")
        sim_gate = restored_gates.get("sim") or {}
        if sim_gate.get("performance_provenance"):
            perf = provenance.current_performance(sim_gate, provenance.candidate_provenance(verified))
            if not perf.get("performance_valid"):
                raise ValueError(f"restored candidate provenance mismatch: {perf.get('reason')}")
        return update
    except Exception:
        conformance_delivery._restore(toolbox, before)
        for _relative, _stage, _data, alias_box, previous in all_aliases:
            conformance_delivery._restore(alias_box, previous)
        _restore_product_bytes(before_products)
        raise
