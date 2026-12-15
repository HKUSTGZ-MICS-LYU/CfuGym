"""Bounded multi-objective search, hypotheses and source parents, all offline."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from agents.cfu_design_agent.cli import build_parser
from agents.cfu_design_agent.flow import instrument, optimize
from agents.cfu_design_agent.runtime import dependencies, llm_step, stage_services
from agents.cfu_design_agent.runtime.llm import LlmResult
from agents.cfu_design_agent.stages import review
from agents.cfu_design_agent.stages.review import candidates, optimize as planner
from agents.tests.common import REPO_ROOT


def point(index, cycles, cells, **fields):
    return {"round": index, "target": "baseline" if index == 0 else "implement",
            "validated": True, "measured": True, "reference_cycles": 1000,
            "cfu_cycles": cycles, "speedup_x100": 100000 // cycles,
            "cost": {"cells": cells}, "improved": index == 0, **fields}


class OptimizationStrategyTest(unittest.TestCase):
    def test_frontier_keeps_tradeoffs_and_drops_dominated_and_equal_points(self):
        points = [point(0, 500, 1000), point(1, 300, 1050), point(2, 700, 800),
                  point(3, 600, 1100), point(4, 500, 1000), point(5, 200, 700, validated=False)]
        self.assertEqual([p["round"] for p in optimize.pareto_frontier(points)], [0, 1, 2])
        self.assertEqual(optimize.select_round(points, "performance")["round"], 1)
        self.assertEqual(optimize.select_round(points, "cost")["round"], 2)
        self.assertEqual(optimize.select_round(points, "balanced")["round"], 1)
        self.assertEqual(optimize.select_round(points, "pareto")["round"], 0)

    def test_exact_ratio_and_cost_basis_are_used(self):
        points = [point(0, 500001, 1000, reference_cycles=1000000),
                  point(1, 500000, 1000, reference_cycles=1000000)]
        self.assertEqual(optimize.select_round(points, "performance")["round"], 1)
        points[1]["cost"] = {"backend": "vivado", "metric": "cfu_post_route_lut", "lut": 1,
                             "part": "other", "target_frequency_mhz": 100}
        self.assertEqual(optimize.select_round(points, "performance")["round"], 0)

    def test_zero_area_is_a_valid_frontier_metric_for_every_objective(self):
        for backend in ("yosys", "vivado"):
            with self.subTest(backend=backend):
                points = [point(0, 500, 10), point(1, 250, 0)]
                if backend == "vivado":
                    for entry in points:
                        entry["cost"] = {"backend": "vivado", "metric": "cfu_post_route_lut",
                                         "part": "p", "target_frequency_mhz": 100,
                                         "lut": entry["cost"]["cells"]}
                for objective in ("performance", "cost", "balanced"):
                    self.assertEqual(optimize.select_round(points, objective)["round"], 1)

    def test_new_cli_defaults_are_explicit_and_legacy_mode_remains_available(self):
        args = build_parser().parse_args(["--loop"])
        self.assertEqual(args.loop_objective, "performance")
        self.assertEqual(args.loop_parent, "incumbent")
        args = build_parser().parse_args(["--loop-objective", "pareto", "--loop-parent", "current"])
        self.assertEqual((args.loop_objective, args.loop_parent), ("pareto", "current"))

    def test_hypothesis_is_bounded_and_reason_only_is_marked_incomplete(self):
        parsed = {"target": "implement", "reason": "Batch  inputs", "hypothesis": {
            "bottleneck": "transfers", "change": "Batch  inputs", "evidence": ["cycles=50"],
            "expected_effect": "reduce command overhead", "risks": ["tail correctness"],
            "validation_plan": "compare exact cycles and conformance"}}
        proposal = optimize.proposal(parsed, 0)
        self.assertTrue(proposal["hypothesis_complete"])
        same = optimize.proposal({**parsed, "hypothesis": {"change": "batch inputs"}}, 0)
        self.assertEqual(proposal["hypothesis_id"], same["hypothesis_id"])
        self.assertNotEqual(proposal["hypothesis_id"], optimize.proposal(parsed, 1)["hypothesis_id"])
        self.assertFalse(optimize.proposal({"reason": "try batching"}, 0)["hypothesis_complete"])

    def test_repeated_proposal_is_rejected_before_spending_candidate_budget(self):
        parsed = {"continue": True, "target": "implement", "reason": "batch"}
        proposal = optimize.proposal(parsed, 0)
        rounds = [point(0, 500, 1000), {**point(1, 600, 1200), **proposal}]
        state = {"loop_optimize": True, "max_iters": 5, "best_candidate": {"round": 0},
                 "candidate_snapshots": {"0": {"round": 0}}, "loop_parent": "incumbent"}
        with mock.patch.object(llm_step, "_complete_llm", return_value=(
                LlmResult('{"continue":true,"target":"implement","reason":"batch"}', used_llm=True), "raw")):
            target, decision, _ = planner._choose_optimization(state, rounds)
        self.assertEqual(target, "")
        self.assertEqual(decision["source"], "duplicate_proposal")

    def test_choose_optimization_recovers_prose_plus_unfenced_json_without_retry(self):
        rounds = [point(0, 634, 616)]
        state = {"loop_optimize": True, "max_iters": 5, "best_candidate": {"round": 0},
                 "candidate_snapshots": {"0": {"round": 0}}, "loop_parent": "incumbent"}
        reply = (
            "Current speedup is 59.87x at 634 cycles.\n"
            '{"continue": true, "target": "implement", "focus": "performance", '
            '"parent_round": 0, "reason": "pipeline LSU beats", '
            '"hypothesis": {"change": "overlap LSU load and XOR"}}'
        )
        with mock.patch.object(llm_step, "_complete_llm", return_value=(LlmResult(reply, used_llm=True), "raw0")) as call:
            target, decision, _ = planner._choose_optimization(state, rounds)
        self.assertEqual(call.call_count, 1)
        self.assertEqual(target, "implement")
        self.assertEqual(decision["source"], "llm")
        self.assertEqual(decision["reason"], "pipeline LSU beats")

    def test_choose_optimization_retries_once_when_reply_is_unparseable_prose(self):
        rounds = [point(0, 634, 616)]
        state = {"loop_optimize": True, "max_iters": 5, "best_candidate": {"round": 0},
                 "candidate_snapshots": {"0": {"round": 0}}, "loop_parent": "incumbent"}
        repaired = (
            '{"continue": true, "target": "implement", "focus": "performance", '
            '"parent_round": 0, "reason": "use burst loads"}'
        )
        replies = [
            (LlmResult("I think we should use burst loads next round.", used_llm=True), "raw0"),
            (LlmResult(repaired, used_llm=True), "raw1"),
        ]
        with mock.patch.object(llm_step, "_complete_llm", side_effect=replies) as call:
            target, decision, raw = planner._choose_optimization(state, rounds)
        self.assertEqual(call.call_count, 2)
        self.assertEqual(call.call_args_list[1].args[2], "optimize_format_retry")
        self.assertEqual(target, "implement")
        self.assertEqual(decision["source"], "llm")
        self.assertEqual(decision["raw_outputs"], ["raw0", "raw1"])
        self.assertEqual(raw, "raw1")

    def test_review_retains_tradeoff_and_selects_by_objective(self):
        from agents.cfu_design_agent.flow import gates
        baseline = point(0, 500, 1000)
        incumbent = {"round": 0, "manifest": "old", "files": []}
        state = {"loop_optimize": False, "loop_objective": "performance", "max_iters": 3,
                 "optimization_round": 1, "optimization_plan": {"target": "implement", "parent_round": 0},
                 "optimization_rounds": [baseline], "best_candidate": incumbent,
                 "gates": {name: {"ok": True} for name in gates.REQUIRED_GATES}}
        state["gates"]["sim"].update(round=1, reference_cycles=1000, cfu_cycles=300, speedup_x100=333)
        state["gates"]["cost"].update(round=1, metrics={"cells": 1050})
        with mock.patch.object(planner, "_snapshot_candidate", return_value={"round": 1, "manifest": "new"}), \
             mock.patch.object(stage_services, "_artifacts_for_stage"), \
             mock.patch.object(stage_services, "_report_review_decision"):
            result = review.review_and_route(state)
        self.assertEqual(result["delivered_round"], 1)
        self.assertEqual(result["optimization_frontier"], [0, 1])
        self.assertEqual(set(result["candidate_snapshots"]), {"0", "1"})
        self.assertTrue(result["optimization_rounds"][-1]["improved"])
        self.assertFalse(result["optimization_rounds"][-1]["dominates_incumbent"])


class CandidateRestoreTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        policy = self.root / "agents/specs/agent_access_policy.yaml"
        policy.parent.mkdir(parents=True)
        policy.write_bytes((REPO_ROOT / "agents/specs/agent_access_policy.yaml").read_bytes())
        run = "agents/generated/runs/strategy-unit"
        self.hw = f"{run}/workspace/design/AgentCfu.scala"
        self.sw = f"{run}/workspace/demo_benchmark/kernel.c"
        self.extra = f"{run}/workspace/demo_benchmark/later.h"
        for path, text in ((self.hw, "verified hardware"), (self.sw, "int k() { return 1; }")):
            full = self.root / path
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(text)
        self.state = {"workdir": str(self.root), "run_root": run, "run_id": "strategy-unit",
                      "apply_patch": True, "design_files": [self.hw], "isa_spec": {"identity": "old"},
                      "isa_revision": 1, "workload_analysis": "old analysis", "gates": {},
                      "benchmark_project": {"kind": "generated_benchmark", "workspace": f"{run}/workspace/demo_benchmark",
                                            "source_path": self.sw},
                      "validation_results": [{"rung": "sim"}], "cost_results": [{}]}
        self.targets = mock.patch.object(stage_services, "_software_targets", return_value=[(self.sw, "")])
        self.targets.start()
        self.addCleanup(self.targets.stop)
        self.alias = self.root / run / "08_isa/cfu_isa.yaml"
        self.alias.parent.mkdir(parents=True, exist_ok=True)
        self.alias.write_text("identity: old\n")
        fingerprints = dependencies.input_fingerprints(self.state)
        self.state["gates"] = {key: {"ok": True, "input_sha256": fingerprints[key]} for key in ("analysis", "isa")}
        self.candidate = planner._snapshot_candidate(self.state, point(0, 500, 1000))

    def test_restores_inputs_and_contract_but_invalidates_gates_and_keeps_ledger(self):
        (self.root / self.hw).write_text("later hardware")
        (self.root / self.sw).write_text("later software")
        (self.root / self.extra).write_text("later dependency")
        state = {**self.state, "isa_spec": {"identity": "new"}, "evaluation_attempts": [{"id": "prior"}],
                 "best_candidate": self.candidate, "gates": {"sim": {"ok": True}, "cost": {"ok": True}}}
        restored = candidates.restore_parent(state, self.candidate)
        self.assertEqual((self.root / self.hw).read_text(), "verified hardware")
        self.assertEqual((self.root / self.sw).read_text(), "int k() { return 1; }")
        self.assertFalse((self.root / self.extra).exists())
        self.assertEqual(restored["isa_spec"], {"identity": "old"})
        self.assertNotIn("sim", restored["gates"])
        self.assertNotIn("evaluation_attempts", restored)
        self.assertNotIn("best_candidate", restored)
        self.assertEqual(restored["repair_evidence_epoch"]["validation_results"], 1)

    def test_restores_tool_visible_contract_alias_as_well_as_state(self):
        self.alias.write_text("identity: child\n")
        restored = candidates.restore_parent(self.state, self.candidate)
        self.assertEqual(self.alias.read_text(), "identity: old\n")
        self.assertEqual(restored["isa_spec"], {"identity": "old"})

    def test_node_wrapper_preserves_only_hash_proven_parent_contract_gates(self):
        from contextlib import nullcontext
        for corrupt_proof in (False, True):
            with self.subTest(corrupt_proof=corrupt_proof):
                child = {**deepcopy(self.state), "isa_spec": {"identity": "child"},
                         "workload_analysis": "child analysis"}
                (self.root / self.hw).write_text("child hardware")
                child["input_fingerprints"] = dependencies.input_fingerprints(child)
                child["gates"] = {key: {"ok": True, "input_sha256": value}
                                  for key, value in child["input_fingerprints"].items()}
                def review_and_route(state):
                    update = candidates.restore_parent(state, self.candidate)
                    update["gates"]["review"] = {"ok": True, "restored_parent": 0, "next": "implement"}
                    if corrupt_proof:
                        update["gates"]["isa"]["input_sha256"] = "not-the-parent"
                    return update
                with mock.patch.object(instrument, "_audit_context", return_value=nullcontext()), \
                     mock.patch.object(instrument, "_with_flow_memory", side_effect=lambda s, u, *a, **k: u):
                    update = instrument._wrap_node(review_and_route)(child)
                self.assertEqual(update["gates"]["isa"]["ok"], not corrupt_proof)
                self.assertTrue(update["gates"]["analysis"]["ok"])
                self.assertNotIn("sim", update["gates"])
                self.assertNotIn("cost", update["gates"])
                self.assertNotIn("hw_build", update["gates"])

    def test_corrupted_snapshot_is_rejected_before_any_source_write(self):
        (self.root / self.hw).write_text("later hardware")
        snapshot = self.root / self.candidate["files"][0]["snapshot"]
        snapshot.write_text("corrupted source")
        with self.assertRaisesRegex(ValueError, "hash mismatched"):
            candidates.restore_parent(self.state, self.candidate)
        self.assertEqual((self.root / self.hw).read_text(), "later hardware")

    def test_mid_restore_io_failure_rolls_back_all_inputs(self):
        from agents.cfu_design_agent.runtime import conformance_delivery
        (self.root / self.hw).write_text("later hardware")
        original = conformance_delivery._restore
        calls = []
        def fail_once(toolbox, inputs):
            calls.append(1)
            if len(calls) == 1:
                path, data = next(iter(inputs.items()))
                original(toolbox, {path: data})
                raise OSError("injected write failure")
            return original(toolbox, inputs)
        with mock.patch.object(conformance_delivery, "_restore", side_effect=fail_once):
            with self.assertRaisesRegex(OSError, "injected"):
                candidates.restore_parent(self.state, self.candidate)
        self.assertEqual((self.root / self.hw).read_text(), "later hardware")

    def test_amaranth_snapshot_excludes_large_emitted_verilog_and_restore_cleans_stale_copy(self):
        run = "agents/generated/runs/amaranth-snap-unit"
        amaranth_src = f"{run}/workspace/design/AgentCfuAmaranth.py"
        emitted_v = f"{run}/workspace/design/AgentCfuVerilog.v"
        sw = f"{run}/workspace/demo_benchmark/kernel.c"
        (self.root / amaranth_src).parent.mkdir(parents=True, exist_ok=True)
        (self.root / amaranth_src).write_text("def make_cfu(params=None):\n    return None\n")
        # Exceeds the 8 MB snapshot cap (reproducing unrolled Amaranth CRC32 output).
        (self.root / emitted_v).write_bytes(b"// generated\n" * 700_000)
        (self.root / sw).parent.mkdir(parents=True, exist_ok=True)
        (self.root / sw).write_text("int k() { return 1; }\n")
        state = {
            "workdir": str(self.root), "run_root": run, "run_id": "amaranth-snap-unit",
            "hw_lang": "amaranth", "apply_patch": True, "design_files": [amaranth_src],
            "isa_spec": {"identity": "crc"}, "isa_revision": 0, "gates": {},
            "benchmark_project": {"kind": "generated_benchmark", "workspace": f"{run}/workspace/demo_benchmark",
                                  "source_path": sw},
        }
        with mock.patch.object(stage_services, "_software_targets", return_value=[(sw, "")]):
            candidate = planner._snapshot_candidate(state, point(0, 500, 125))
            snapped_sources = {rec["source"] for rec in candidate["files"]}
            self.assertIn(amaranth_src, snapped_sources)
            self.assertNotIn(emitted_v, snapped_sources)

            # Mutating Amaranth source and restoring removes the stale emitted Verilog.
            (self.root / amaranth_src).write_text("# broken round 1\n")
            candidates.restore_parent(state, candidate)
        self.assertEqual((self.root / amaranth_src).read_text(), "def make_cfu(params=None):\n    return None\n")
        self.assertFalse((self.root / emitted_v).exists())

    def test_verilog_mode_retains_agent_cfu_verilog_in_snapshot(self):
        run = "agents/generated/runs/verilog-snap-unit"
        verilog_src = f"{run}/workspace/design/AgentCfuVerilog.v"
        sw = f"{run}/workspace/demo_benchmark/kernel.c"
        (self.root / verilog_src).parent.mkdir(parents=True, exist_ok=True)
        (self.root / verilog_src).write_text("module AgentCfuVerilog; endmodule\n")
        (self.root / sw).parent.mkdir(parents=True, exist_ok=True)
        (self.root / sw).write_text("int k() { return 1; }\n")
        state = {
            "workdir": str(self.root), "run_root": run, "run_id": "verilog-snap-unit",
            "hw_lang": "verilog", "apply_patch": True, "design_files": [verilog_src],
            "isa_spec": {"identity": "v"}, "isa_revision": 0, "gates": {},
            "benchmark_project": {"kind": "generated_benchmark", "workspace": f"{run}/workspace/demo_benchmark",
                                  "source_path": sw},
        }
        with mock.patch.object(stage_services, "_software_targets", return_value=[(sw, "")]):
            candidate = planner._snapshot_candidate(state, point(0, 500, 100))
        self.assertIn(verilog_src, {rec["source"] for rec in candidate["files"]})


class TerminalIncumbentDeliveryTest(unittest.TestCase):
    def setUp(self):
        from agents.cfu_design_agent.flow import gates
        from agents.cfu_design_agent.runtime import provenance

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        policy = self.root / "agents/specs/agent_access_policy.yaml"
        policy.parent.mkdir(parents=True)
        policy.write_bytes((REPO_ROOT / "agents/specs/agent_access_policy.yaml").read_bytes())
        self.run = "agents/generated/runs/delivery-unit"
        self.hw = f"{self.run}/workspace/design/AgentCfu.scala"
        self.fiber = f"{self.run}/workspace/design/AgentCfuFiber.scala"
        self.sw = f"{self.run}/workspace/demo_benchmark/kernel.c"
        self.extra = f"{self.run}/workspace/demo_benchmark/broken_extra.h"
        self.rtl = f"{self.run}/workspace/soc/MiCoSoc.v"
        self.embench_yaml = f"{self.run}/10_validation/embench.yaml"
        self.sim_yaml = f"{self.run}/10_validation/sim.yaml"
        self.cost_yaml = f"{self.run}/11_cost/result.yaml"
        for rel, text in (
            (self.hw, "class AgentCfu // round 0\n"),
            (self.fiber, "class AgentCfuFiber // round 0\n"),
            (self.sw, "int k() { return 42; }\n"),
            (self.rtl, "module MiCoSoc; // round 0\nendmodule\n"),
            (self.embench_yaml, "status: passed\nspeedup_x100: 400\n"),
            (self.sim_yaml, "terminal_reason: passed\nspeedup_x100: 400\n"),
            (self.cost_yaml, "status: passed\ncommands: []\n"),
        ):
            full = self.root / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(text)
        self.state = {
            "workdir": str(self.root), "run_root": self.run, "run_id": "delivery-unit",
            "hw_lang": "spinal", "apply_patch": True, "loop_optimize": True,
            "loop_objective": "performance", "loop_parent": "incumbent",
            "max_iters": 2, "verify_submissions": 1, "conformance_mode": "dev",
            "conformance_promote": False, "implementation_design_type": "complete",
            "design_files": [self.hw, self.fiber], "changed_design_files": [self.hw],
            "changed_sw_files": [self.sw], "isa_spec": {"identity": "r0"}, "isa_revision": 0,
            "workload_analysis": "r0 analysis", "optimization_round": 0,
            "evaluation_id": "eval-r0", "repair_evidence_epoch": {"validation_results": 1},
            "benchmark_project": {
                "kind": "generated_benchmark",
                "workspace": f"{self.run}/workspace/demo_benchmark",
                "source_path": self.sw,
            },
            "gates": {},
        }
        self.targets = mock.patch.object(stage_services, "_software_targets", return_value=[(self.sw, "")])
        self.targets.start()
        self.addCleanup(self.targets.stop)
        fp = dependencies.input_fingerprints(self.state)
        self.state["input_fingerprints"] = fp
        self.state["gates"] = {
            name: {"ok": True, **({"input_sha256": fp[name]} if name in fp else {})}
            for name in gates.required_gates(self.state)
        }
        self.state["gates"]["sim"].update(
            round=0, verify_submission=1, evaluation_id="eval-r0",
            evidence_epoch={"validation_results": 1},
            reference_cycles=1000, cfu_cycles=250, speedup_x100=400,
            correctness_ok=True, timing_ok=True, performance_valid=True,
            terminal_reason="passed",
            performance_provenance=provenance.candidate_provenance(self.state),
        )
        self.state["gates"]["cost"].update(
            round=0, verify_submission=1, evaluation_id="eval-r0",
            evidence_epoch={"validation_results": 1},
            metrics={"cells": 500},
        )
        self.round0 = point(0, 250, 500)
        self.candidate0 = planner._snapshot_candidate(self.state, self.round0)

    def _mutate_to_failed_round1(self) -> dict:
        from copy import deepcopy as _dc
        (self.root / self.hw).write_text("class AgentCfu // broken round 1\n")
        (self.root / self.sw).write_text("int k() { return -1; }\n")
        (self.root / self.extra).write_text("#define BROKEN 1\n")
        (self.root / self.rtl).write_text("module MiCoSoc; // broken round 1\nendmodule\n")
        (self.root / self.embench_yaml).write_text("status: failed\n")
        (self.root / self.sim_yaml).write_text("terminal_reason: verify_failed\n")
        (self.root / self.cost_yaml).write_text("status: failed\ncommands: []\n")
        failed = _dc(self.state)
        failed.update(
            verify_submissions=2, optimization_round=1, evaluation_id="eval-r1",
            isa_spec={"identity": "r1-broken"}, stopped_at="sim",
            optimization_rounds=[self.round0],
            optimization_plan={"round": 1, "target": "implement", "reason": "aggressive unroll", "parent_round": 0},
            best_candidate=self.candidate0,
            candidate_snapshots={"0": self.candidate0},
            optimization_frontier=[0],
        )
        failed["input_fingerprints"] = dependencies.input_fingerprints(failed)
        failed["gates"]["sim"].update(ok=False, round=1, verify_submission=2, evaluation_id="eval-r1",
                                      terminal_reason="verify_failed", correctness_ok=False, performance_valid=False)
        failed["gates"]["cost"].update(ok=False, round=1, verify_submission=2, evaluation_id="eval-r1", metrics={})
        return failed

    def test_loop_failed_later_round_restores_validated_incumbent_for_delivery(self):
        from contextlib import nullcontext
        from agents.cfu_design_agent.flow import gates
        from agents.cfu_design_agent.runtime import provenance

        failed = self._mutate_to_failed_round1()
        with mock.patch.object(instrument, "_audit_context", return_value=nullcontext()), \
             mock.patch.object(instrument, "_with_flow_memory", side_effect=lambda s, u, *a, **k: u):
            update = instrument._wrap_node(review.review_and_route)(failed)
        final_state = {**failed, **update}
        self.assertEqual(update["status"], "complete")
        self.assertEqual(update["termination_reason"], "BUDGET_EXHAUSTED")
        self.assertEqual(update["delivered_round"], 0)
        self.assertEqual(update["gates"]["review"]["restored_delivery"], 0)
        self.assertEqual(update["gates"]["review"]["fallback_from_status"], "failed")
        self.assertEqual(len(update["optimization_rounds"]), 2)
        self.assertFalse(update["optimization_rounds"][1]["validated"])
        self.assertEqual((self.root / self.hw).read_text(), "class AgentCfu // round 0\n")
        self.assertEqual((self.root / self.sw).read_text(), "int k() { return 42; }\n")
        self.assertFalse((self.root / self.extra).exists())
        self.assertEqual((self.root / self.rtl).read_text(), "module MiCoSoc; // round 0\nendmodule\n")
        self.assertIn("speedup_x100: 400", (self.root / self.embench_yaml).read_text())
        self.assertIn("status: passed", (self.root / self.cost_yaml).read_text())
        dependencies.completed_gate_inputs(final_state)
        self.assertTrue(gates._is_complete(final_state))
        perf = provenance.current_performance(final_state["gates"]["sim"], provenance.candidate_provenance(final_state))
        self.assertTrue(perf["performance_valid"])

    def test_first_accept_saves_snapshot_without_planner(self):
        with mock.patch.object(planner, '_choose_optimization', side_effect=AssertionError('extra exploration')):
            update = review.review_and_route({**self.state, 'stop_at_first_accept': True})
        self.assertEqual(update['status'], 'complete')
        self.assertEqual(update['termination_reason'], 'ACCEPT')
        self.assertEqual(update['best_candidate']['round'], 0)
        self.assertEqual(update['gates']['review']['optimization']['source'], 'first_accept')
        self.assertEqual(update['gates']['review']['next'], 'final_report')

    def test_loop_worse_passing_final_round_restores_selected_incumbent(self):
        from contextlib import nullcontext
        from agents.cfu_design_agent.flow import gates
        from agents.cfu_design_agent.runtime import provenance

        worse = self._mutate_to_failed_round1()
        worse["stopped_at"] = ""
        worse["input_fingerprints"] = dependencies.input_fingerprints(worse)
        for name, digest in worse["input_fingerprints"].items():
            if name in worse["gates"]:
                worse["gates"][name]["ok"] = True
                worse["gates"][name]["input_sha256"] = digest
        worse["gates"]["sim"].update(
            ok=True, round=1, verify_submission=2, evaluation_id="eval-r1",
            reference_cycles=1000, cfu_cycles=500, speedup_x100=200,
            correctness_ok=True, timing_ok=True, performance_valid=True,
            terminal_reason="passed",
            performance_provenance=provenance.candidate_provenance(worse),
        )
        worse["gates"]["cost"].update(ok=True, round=1, verify_submission=2, evaluation_id="eval-r1",
                                      metrics={"cells": 600})
        with mock.patch.object(instrument, "_audit_context", return_value=nullcontext()), \
             mock.patch.object(instrument, "_with_flow_memory", side_effect=lambda s, u, *a, **k: u):
            update = instrument._wrap_node(review.review_and_route)(worse)
        final_state = {**worse, **update}
        self.assertEqual(update["status"], "complete")
        self.assertEqual(update["delivered_round"], 0)
        self.assertEqual(update["gates"]["review"]["restored_delivery"], 0)
        self.assertNotIn("fallback_from_status", update["gates"]["review"])
        self.assertEqual((self.root / self.hw).read_text(), "class AgentCfu // round 0\n")
        self.assertEqual(final_state["gates"]["sim"]["speedup_x100"], 400)
        self.assertTrue(gates._is_complete(final_state))

    def test_initial_candidate_does_not_inherit_later_repair_epoch(self):
        from agents.cfu_design_agent.runtime import provenance

        self.state.pop("repair_evidence_epoch")
        for key in ("sim", "cost"):
            self.state["gates"][key]["evidence_epoch"] = {}
        self.state["gates"]["sim"]["performance_provenance"] = provenance.candidate_provenance(self.state)
        self.candidate0 = planner._snapshot_candidate(self.state, self.round0)
        failed = self._mutate_to_failed_round1()
        failed["repair_evidence_epoch"] = {"validation_results": 5}
        update = review.review_and_route(failed)
        self.assertEqual(update["status"], "complete")
        self.assertEqual(update["repair_evidence_epoch"], {})
        self.assertEqual(update["gates"]["review"]["restored_delivery"], 0)

    def test_inconsistent_snapshot_epoch_still_rejects_delivery(self):
        # The stored sim proof belongs to epoch 1, not the candidate's epoch 2.
        self.state["repair_evidence_epoch"] = {"validation_results": 2}
        self.candidate0 = planner._snapshot_candidate(self.state, self.round0)
        failed = self._mutate_to_failed_round1()
        update = review.review_and_route(failed)
        self.assertEqual(update["status"], "failed")
        self.assertIn("provenance mismatch", update["gates"]["review"]["delivery_restore_error"])
        self.assertEqual((self.root / self.hw).read_text(), "class AgentCfu // broken round 1\n")

    def test_corrupted_delivery_snapshot_rolls_back_and_keeps_failed_status(self):
        failed = self._mutate_to_failed_round1()
        snapshot_file = self.root / self.candidate0["files"][0]["snapshot"]
        snapshot_file.write_text("tampered bytes")
        update = review.review_and_route(failed)
        self.assertEqual(update["status"], "failed")
        self.assertNotIn("restored_delivery", update["gates"]["review"])
        self.assertIn("hash mismatched", update["gates"]["review"]["delivery_restore_error"])
        self.assertEqual((self.root / self.hw).read_text(), "class AgentCfu // broken round 1\n")

    def test_abstain_is_never_overridden_by_incumbent_delivery(self):
        failed = self._mutate_to_failed_round1()
        failed["termination_reason"] = "ABSTAIN"
        failed["gates"]["isa"]["abstain"] = True
        update = review.review_and_route(failed)
        self.assertEqual(update["status"], "blocked")
        self.assertEqual(update["termination_reason"], "ABSTAIN")
        self.assertNotIn("restored_delivery", update["gates"]["review"])


if __name__ == "__main__":
    unittest.main()
