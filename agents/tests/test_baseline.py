"""Offline contracts for the no-LLM reference baseline command."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from cfubench import __main__ as cli, baseline, embench, runs


class BaselineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        patch = mock.patch.object(runs, "RUNS", self.base / "runs")
        patch.start()
        self.addCleanup(patch.stop)

    def test_verdict_requires_verify_pass_and_positive_cycles(self):
        observations = {
            "steps": {
                "reference_sw": {"status": "ok"},
                "reference_sim": {"status": "ok"},
            },
            "reference": {"stdout_tail": (
                "CFU_AGENT_PROFILE crc32=1000\n"
                "EMBENCH_VERIFY_PASS benchmark=crc32 verify=1 result=42\n"
            )},
        }
        verdict = baseline._verdict("crc32", 0, observations)
        self.assertEqual(verdict["status"], "passed")
        self.assertEqual(verdict["cycles"], 1000)
        observations["steps"]["reference_sim"]["status"] = "failed"
        verdict = baseline._verdict("crc32", 0, observations)
        self.assertEqual(verdict["status"], "infra_error")
        self.assertEqual(verdict["reason"], "reference_sim_failed")
        observations = {
            "steps": {"reference_sw": {"status": "ok"},
                      "reference_sim": {"status": "ok"}},
            "reference": {"stdout_tail": "CFU_AGENT_PROFILE crc32=1000\n"},
        }
        verdict = baseline._verdict("crc32", 0, observations)
        self.assertEqual((verdict["status"], verdict["reason"]),
                         ("failed", "reference_invalid"))
        self.assertIsNone(baseline._verdict("crc32", 0, None)["cycles"])

    def test_check_baseline_cli_defaults_and_selection(self):
        args = cli.parser().parse_args(["check-baseline"])
        self.assertEqual(args.image, "cfubench/solver:p2")
        self.assertEqual(args.timeout, 600)
        self.assertEqual(args.hw_lang, "verilog")
        preset, tasks, weights = baseline.benchmark.select_tasks(args)
        self.assertEqual(preset, "mini")
        self.assertEqual(tasks, list(embench.MINI_TASKS))
        self.assertEqual(weights, embench.MINI_WEIGHTS)

    def test_dispatch_writes_summary_and_reports_failure(self):
        args = cli.parser().parse_args([
            "check-baseline", "--tasks", "crc32", "--batch-id", "unit-baseline",
        ])
        result = {
            "task": "crc32", "hw_lang": "verilog", "cost_backend": "yosys",
            "status": "passed", "reason": None, "cycles": 1000,
        }
        with mock.patch.object(baseline.platform_snapshot, "ensure_snapshot",
                               return_value=SimpleNamespace(digest="sha256:platform")), \
             mock.patch.object(baseline.opencode, "docker_image_digest",
                               return_value="sha256:image"), \
             mock.patch.object(baseline, "check_task", return_value=result):
            summary = baseline.dispatch(args)
        self.assertEqual(summary["status"], "passed")
        self.assertEqual(summary["image_digest"], "sha256:image")
        self.assertTrue(Path(summary["result"]).is_file())
        self.assertEqual(json.loads(Path(summary["result"]).read_text()), summary)


if __name__ == "__main__":
    unittest.main()
