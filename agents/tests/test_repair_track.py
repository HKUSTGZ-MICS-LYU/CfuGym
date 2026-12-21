"""Offline contract tests for the opt-in repair/optimize track."""

import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from cfubench import __main__ as cli, docker_grade, embench, repair, runs


class RepairTrackTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.platform = self.base / "platform"
        self.platform.mkdir()
        patch = mock.patch.object(runs, "RUNS", self.base / "runs")
        patch.start()
        self.addCleanup(patch.stop)

    def args(self, *extra):
        return cli.parser().parse_args([
            "repair", "--task", "crc32", "--hw-lang", "verilog",
            "--model", "test/model", "--image", "solver:test",
            "--max-rounds", "2", "--keep-rounds", "1", "--run-id", "unit-track",
            *extra,
        ])

    def test_feedback_excludes_private_fields_and_keeps_metrics(self):
        report = {
            "status": "failed", "stage": "sim", "reason": "speedup_floor",
            "private_marker": "do-not-leak",
            "logs": ["/private/log"],
            "gates": {
                "reference": {"cycles": 900},
                "sim": {"correctness_ok": True, "timing_ok": True,
                        "terminal_reason": "speedup_floor", "reference_cycles": 900,
                        "cfu_cycles": 950, "speedup_x100": 94,
                        "cfu_execution": {"ok": True}},
                "cost": {"ok": True, "backend": "yosys", "num_cells": 120,
                         "max_yosys_cells": 1000},
            },
        }
        feedback = repair.feedback_payload(report, round_number=1, mode="repair")
        encoded = json.dumps(feedback)
        self.assertEqual(feedback["reason"], "speedup_floor")
        self.assertEqual(feedback["sim"]["speedup_x100"], 94)
        self.assertEqual(feedback["cost"]["num_cells"], 120)
        self.assertNotIn("do-not-leak", encoded)
        self.assertNotIn("/private/log", encoded)
        self.assertNotIn("logs", feedback)

    def test_rank_prefers_passed_correct_cost_valid_rounds(self):
        passed = {"status": "passed", "gates": {
            "sim": {"correctness_ok": True},
            "cost": {"ok": True, "num_cells": 100}}}
        budget_failure = {"status": "failed", "gates": {
            "sim": {"correctness_ok": True},
            "cost": {"ok": False, "num_cells": 1}}}
        infra = {"status": "infra_error", "gates": {}}
        self.assertGreater(repair._rank(passed), repair._rank(budget_failure))
        self.assertGreater(repair._rank(budget_failure), repair._rank(infra))

    def test_repair_loop_seeds_previous_candidate_feedback_and_prunes_heavy_dirs(self):
        reports = [
            {"evaluation_id": "bench_repair_unit_1", "status": "failed",
             "stage": "sim", "reason": "speedup_floor",
             "gates": {"sim": {"correctness_ok": True, "timing_ok": True,
                               "speedup_x100": 94, "reference_cycles": 900,
                               "cfu_cycles": 950},
                        "cost": {"ok": True, "num_cells": 120}}},
            {"evaluation_id": "bench_repair_unit_2", "status": "passed",
             "gates": {"sim": {"correctness_ok": True, "timing_ok": True,
                               "speedup_x100": 112, "reference_cycles": 900,
                               "cfu_cycles": 803},
                        "cost": {"ok": True, "num_cells": 100}}},
        ]
        seen = []

        def fake_agent(root, instruction, round_args, cfg, platform_repo=None, image=None):
            seen.append((root, instruction))
            # Make a valid co-design change for runs.seal().
            for rel, marker in (("src/crc_32.c", "// repair round"),
                                ("design/AgentCfuVerilog.v", "// repair round")):
                path = root / "work" / rel
                path.write_text(path.read_text() + f"\n{marker} {len(seen)}\n")
            (root / "scratch").mkdir(exist_ok=True)
            (root / "scratch" / "large.bin").write_bytes(b"x" * 1024)
            (root / "home").mkdir(exist_ok=True)
            (root / "home" / ".seeded").write_text("x")
            (root / "agent.json").write_text(json.dumps({
                "status": "completed", "exit_code": 0, "elapsed_ms": 1,
            }))

        def fake_grade(root, *, image, grade_timeout, allow_platform_drift=False, track=None):
            return reports.pop(0)

        args = self.args("--mode", "optimize")
        with mock.patch.object(repair.platform_snapshot, "ensure_snapshot",
                               return_value=SimpleNamespace(
                                   digest="sha256:platform", root=self.platform)), \
             mock.patch.object(repair.opencode, "docker_image_digest",
                               return_value="sha256:image"), \
             mock.patch.object(docker_grade, "grade", side_effect=fake_grade):
            result = repair.dispatch(args, run_agent=fake_agent)

        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["selected_round"], 2)
        self.assertEqual(len(seen), 2)
        self.assertIn("round 1 of 2 (1 submission round(s) remain after this round", seen[0][1])
        self.assertIn("FINAL round of a multi-round evaluation: round 2 of 2 (0 submission rounds remain", seen[1][1])
        self.assertIn("REPAIR/OPTIMIZE TRACK FEEDBACK", seen[1][1])
        self.assertIn("speedup_x100", seen[1][1])
        # Round two starts with round one's candidate, not a fresh public tree.
        self.assertIn("repair round", (seen[1][0] / "work/src/crc_32.c").read_text())
        manifest = json.loads(Path(result["result"]).read_text())
        self.assertEqual(manifest["final"]["selected_round"], 2)
        self.assertTrue(manifest["rounds"][0]["pruned"])
        self.assertFalse((runs.run_dir("unit-track-r01")).exists())
        kept = runs.run_dir("unit-track-r02")
        self.assertTrue(kept.exists())
        self.assertFalse((kept / "scratch").exists())
        self.assertFalse((kept / "home").exists())
        self.assertTrue((Path(result["result"]).parent / "reports/round-01.json").exists())
        self.assertTrue((Path(result["result"]).parent / "reports/round-02.json").exists())

    def test_explicit_submission_is_graded_even_if_agent_exits_abnormally(self):
        report = {"evaluation_id": "bench_repair_submit_1", "status": "passed",
                  "gates": {"sim": {"correctness_ok": True, "timing_ok": True,
                                    "speedup_x100": 110},
                            "cost": {"ok": True, "num_cells": 90}}}

        def fake_agent(root, instruction, round_args, cfg, platform_repo=None, image=None):
            for rel in ("src/crc_32.c", "design/AgentCfuVerilog.v"):
                path = root / "work" / rel
                path.write_text(path.read_text() + "\n// explicit submit\n")
            runs.seal(root, require_agent=False)
            (root / "agent.json").write_text(json.dumps({
                "status": "timeout", "exit_code": None, "elapsed_ms": 1,
            }))
            raise ValueError("OpenCode timeout after explicit submit")

        args = self.args("--max-rounds", "1")
        with mock.patch.object(repair.platform_snapshot, "ensure_snapshot",
                               return_value=SimpleNamespace(
                                   digest="sha256:platform", root=self.platform)), \
             mock.patch.object(repair.opencode, "docker_image_digest",
                               return_value="sha256:image"), \
             mock.patch.object(docker_grade, "grade",
                               return_value=report) as grade:
            result = repair.dispatch(args, run_agent=fake_agent)
        grade.assert_called_once()
        self.assertEqual(result["status"], "passed")
        record = json.loads(Path(result["result"]).read_text())["rounds"][0]
        self.assertEqual(record["agent_status"], "timeout")


if __name__ == "__main__":
    unittest.main()
