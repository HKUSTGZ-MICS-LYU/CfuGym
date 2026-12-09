"""Hardware-language dimension of the experiment harness (offline contract tests).

``--hw-langs`` schedules the AgentCfu hardware language as a first-class
dimension: one cell and one run-name token per language, ``--hw-lang`` rendered
by the harness (and rejected in the ``--`` passthrough), the observed language
and the ``--loop`` round ledger collected per run, and languages that never pool
into one aggregated number.

No model, EDA tool or sbt call happens here: synthetic artifacts and dry runs
only, and every seam is patched on its OWNING module.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import yaml

from agents.cfu_design_agent.runtime.artifacts import _safe_run_id
from agents.experiments import run_matrix as rm
from agents.experiments.harness import cli as harness_cli
from agents.experiments.harness import collection, layers, metrics, naming, reporting

REPORT = """# CFU Design Agent Report
Task: Accelerate the embench-iot benchmark crc32 with a CFU.
Status: complete
Run root: agents/generated/runs/x

## Gates
- sim: {'ok': True, 'skipped': False, 'round': 0, 'reference_cycles': 1000, 'cfu_cycles': 500, 'speedup_x100': 200, 'attribution': '', 'repair_decision': {}, 'next': 'estimate_cost'}
- cost: {'ok': True, 'skipped': False, 'reason': '', 'round': 0, 'next': 'review_and_route'}

## Validation Ladder
- verify submissions: 2/5
- repairs used: 1/4 (iteration=1)
"""

RUN_YAML = """status: complete
llm_request: {config: test-a, model: TEST-A, base_url: 'https://gw/v1'}
visibility: {level: extended}
profile_cache: {status: hit, key: abc}
"""

EMBENCH = """benchmark: crc32
reference_cycles: 1000
cfu_cycles: 500
speedup_x100: 200
min_speedup_x100: 105
attribution: ''
status: passed
"""

STDOUT = """status=complete
visibility=extended
report=agents/generated/runs/x/report.md

summary:
  speedup       = 2.00x

token_usage:
  calls       = 10
  input_tokens= 100
  output_tokens= 200
  total_tokens= 300
"""

LOOP_LEDGER = {
    "rounds": [
        {"round": 0, "target": "baseline", "measured": True, "validated": True,
         "speedup_x100": 120, "cost": {"backend": "vivado", "lut": 100.0, "ff": 10.0, "dsp": 0.0},
         "improved": True},
        {"round": 1, "target": "implement", "measured": True, "validated": True,
         "speedup_x100": 200, "cost": {"backend": "vivado", "lut": 150.0, "ff": 12.0, "dsp": 1.0},
         "improved": True},
        {"round": 2, "target": "implement", "measured": False, "validated": False,
         "speedup_x100": None, "cost": {}},
    ],
    "best_round": 1,
    "final_round": 2,
}


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _fixture(tmp: Path, *, stdout: str = STDOUT, report: str = REPORT,
             run_yaml: str = RUN_YAML, embench: str = EMBENCH) -> tuple[Path, Path]:
    run_dir = _write(tmp / "harness" / "run_name" / "stdout.log", stdout).parent
    _write(run_dir / "stderr.log", "")
    fw = tmp / "agents" / "generated" / "runs" / "run_name"
    _write(fw / "report.md", report)
    _write(fw / "run.yaml", run_yaml)
    _write(fw / "10_validation" / "embench.yaml", embench)
    return run_dir, fw


def _job(**over) -> dict:
    job = {"model": "test-a", "benchmark": "crc32", "repeat": 1, "max_iters": 5, "infra_retry": 0}
    job.update(over)
    return job


class VocabularyTest(unittest.TestCase):
    def test_known_languages_and_default(self) -> None:
        self.assertEqual(naming.HW_LANGS, ("spinal", "verilog", "amaranth"))
        self.assertEqual(naming.DEFAULT_HW_LANG, "spinal")
        for lang in naming.HW_LANGS:
            self.assertEqual(naming.normalize_hw_lang(lang), lang)
            self.assertEqual(naming.normalize_hw_lang(lang.upper()), lang)
        for unknown in ("", None, "vhdl", "spinal2", 7):
            self.assertEqual(naming.normalize_hw_lang(unknown), "")

    def test_run_name_token_only_when_scheduled(self) -> None:
        # A job without a language keeps the canonical name byte for byte.
        self.assertEqual(rm.make_run_name("e", "glm-5.2", "crc32", 1, 5), "e-glm52-crc32-r01-mi5")
        self.assertEqual(rm.make_run_name("e", "glm-5.2", "crc32", 1, 5, hw_lang=""),
                         "e-glm52-crc32-r01-mi5")
        self.assertEqual(rm.make_run_name("e", "glm-5.2", "crc32", 1, 5, hw_lang="verilog"),
                         "e-glm52-crc32-r01-mi5-hw-verilog")
        # Token order: layer, then language, then infra retry.
        self.assertEqual(
            rm.make_run_name("e", "glm-5.2", "crc32", 1, 5, infra_retry=2,
                             layer="l1-isa", hw_lang="amaranth"),
            "e-glm52-crc32-r01-mi5-l1-isa-hw-amaranth-infra2")
        self.assertTrue(_safe_run_id("e-glm52-crc32-r01-mi5-hw-amaranth"))

    def test_names_stay_unique_per_language(self) -> None:
        names = {
            rm.make_run_name("e", model, bench, repeat, 5, hw_lang=lang)
            for model in ("glm-5.2", "kimi-k3")
            for bench in ("crc32", "md5sum")
            for repeat in (1, 2)
            for lang in naming.HW_LANGS
        }
        self.assertEqual(len(names), 2 * 2 * 2 * 3)

    def test_job_run_name_reads_the_job_language(self) -> None:
        self.assertEqual(rm.job_run_name(_job(hw_lang="verilog"), "e", 5),
                         "e-test-a-crc32-r01-mi5-hw-verilog")
        self.assertEqual(rm.job_run_name(_job(), "e", 5), "e-test-a-crc32-r01-mi5")


class MatrixShapeTest(unittest.TestCase):
    def test_default_expansion_has_no_language_dimension(self) -> None:
        jobs = rm.expand_matrix(("a", "b"), ("x", "y", "z"), 3)
        self.assertEqual(len(jobs), 18)
        for job in jobs:
            self.assertNotIn("hw_lang", job)

    def test_languages_multiply_the_matrix_and_stay_innermost(self) -> None:
        jobs = rm.expand_matrix(("a",), ("x", "y"), 2, hw_langs=("verilog", "spinal"))
        self.assertEqual(len(jobs), 2 * 2 * 2)
        self.assertEqual([job["hw_lang"] for job in jobs],
                         ["verilog", "spinal"] * 4)
        # Same model/benchmark/repeat, different language: adjacent cells.
        self.assertEqual({(job["model"], job["benchmark"], job["repeat"]) for job in jobs[:2]},
                         {("a", "x", 1)})

    def test_duplicate_and_unknown_languages(self) -> None:
        jobs = rm.expand_matrix(("a",), ("x",), 1, hw_langs=("verilog", "verilog", "spinal"))
        self.assertEqual([job["hw_lang"] for job in jobs], ["verilog", "spinal"])
        with self.assertRaises(ValueError):
            rm.expand_matrix(("a",), ("x",), 1, hw_langs=("vhdl",))

    def test_filter_jobs_selects_one_language_arm(self) -> None:
        jobs = rm.expand_matrix(("a",), ("x",), 2, hw_langs=naming.HW_LANGS)
        for job in jobs:
            job["exp_id"] = "e"
            job["max_iters"] = 5
        kept = rm.filter_jobs(jobs, ["hw-amaranth"])
        self.assertEqual(len(kept), 2)
        self.assertEqual({job["hw_lang"] for job in kept}, {"amaranth"})


class ArgvTest(unittest.TestCase):
    def test_language_precedes_the_forwarded_tail(self) -> None:
        argv = rm.build_argv("python3", "", None, "cfg", "crc32", "run", 5, "standard", "on",
                             ("--no-llvm-ir",), ("--skip-sim", "--task", "accelerate"),
                             "verilog")
        self.assertEqual(argv[-3:], ["--skip-sim", "--task", "accelerate"])
        self.assertEqual(argv[-5:-3], ["--hw-lang", "verilog"])
        self.assertEqual(argv[-6], "--no-llvm-ir")
        # No language scheduled: no flag at all.
        plain = rm.build_argv("python3", "", None, "cfg", "crc32", "run", 5, "standard", "on",
                              (), ("--skip-sim",))
        self.assertNotIn("--hw-lang", plain)

    def test_agent_cli_accepts_the_rendered_language(self) -> None:
        from agents.cfu_design_agent import cli as agent_cli

        argv = rm.agent_script_args("cfg", "crc32", "run", 5, "extended", "on", (), (), "amaranth")
        parsed = agent_cli.build_parser().parse_args(argv[1:])
        self.assertEqual(parsed.hw_lang, "amaranth")

    def test_passthrough_cannot_set_the_language(self) -> None:
        for arg in ("--hw-lang", "--hw-lang=verilog"):
            with self.subTest(arg=arg), self.assertRaises(SystemExit):
                harness_cli.validate_agent_args([arg])


class DryRunScheduleTest(unittest.TestCase):
    def _invoke(self, root: Path, *extra: str, preset=rm):
        config = root / "agents" / "llm_configs" / "test-a.json"
        if not config.exists():
            _write(config, json.dumps({"name": "test-a", "model": "TEST-A"}))
        stdout = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(stdout))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            code = preset.main([
                "--exp-id", "hwl-test", "--models", "test-a", "--benchmarks", "crc32",
                "--repeats", "1", "--workdir", str(root), "--out-root", str(root / "out"),
                "--conda-env", "", "--dry-run", "--no-sbt-lock", *extra,
            ])
        return code, stdout.getvalue()

    @staticmethod
    def _run_lines(text: str) -> list[str]:
        return [line for line in text.splitlines() if line.startswith("[dry ] hwl-test-")]

    def test_one_experiment_schedules_every_language_arm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code, text = self._invoke(root, "--hw-langs", "spinal,verilog,amaranth",
                                      "--", "--loop", "--cost-backend", "vivado")
            self.assertEqual(code, 0)
            lines = self._run_lines(text)
            self.assertEqual(len(lines), 3, text)
            for lang in naming.HW_LANGS:
                line = next(item for item in lines if f"-hw-{lang}:" in item)
                self.assertIn(f"--hw-lang {lang}", line)
                self.assertIn("--loop", line)
                self.assertIn("--cost-backend vivado", line)
            meta = yaml.safe_load((root / "out" / "hwl-test" / "experiment.yaml").read_text())
            self.assertEqual(meta["hw_langs"], ["spinal", "verilog", "amaranth"])
            self.assertEqual(sorted(job["hw_lang"] for job in meta["schedule_jobs"]),
                             ["amaranth", "spinal", "verilog"])
            for lang in naming.HW_LANGS:
                self.assertIn(f"--hw-lang {lang}",
                              " ".join(meta["argv_templates_by_hw_lang"][lang]))

    def test_only_selects_a_single_language_arm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code, text = self._invoke(root, "--hw-langs", "spinal,verilog", "--only=-hw-verilog")
            self.assertEqual(code, 0)
            lines = self._run_lines(text)
            self.assertEqual(len(lines), 1, text)
            self.assertIn("-hw-verilog:", lines[0])
            self.assertIn("--hw-lang verilog", lines[0])

    def test_unknown_language_is_fatal_before_any_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(SystemExit):
                self._invoke(root, "--hw-langs", "verilog,vhdl")
            self.assertFalse((root / "out" / "hwl-test" / "experiment.yaml").exists())

    def test_passthrough_language_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(SystemExit):
                self._invoke(root, "--", "--hw-lang", "verilog")
            self.assertFalse((root / "out" / "hwl-test" / "experiment.yaml").exists())

    def test_language_schedule_cannot_change_inside_an_experiment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(self._invoke(root, "--hw-langs", "verilog")[0], 0)
            path = root / "out" / "hwl-test" / "experiment.yaml"
            # Same schedule re-enters (sliced runs are allowed).
            self.assertEqual(self._invoke(root, "--hw-langs", "verilog")[0], 0)
            original = path.read_bytes()
            for changed in ((), ("--hw-langs", "verilog,amaranth"), ("--hw-langs", "spinal")):
                with self.subTest(changed=changed), self.assertRaises(SystemExit):
                    self._invoke(root, *changed)
            self.assertEqual(path.read_bytes(), original)

    def test_no_language_dimension_keeps_legacy_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code, text = self._invoke(root)
            self.assertEqual(code, 0)
            self.assertNotIn("--hw-lang", text)
            meta = yaml.safe_load((root / "out" / "hwl-test" / "experiment.yaml").read_text())
            self.assertEqual(meta["hw_langs"], [])
            self.assertNotIn("argv_templates_by_hw_lang", meta)
            self.assertNotIn("hw_lang", meta["schedule_jobs"][0])

    def test_collect_only_restores_the_archived_languages(self) -> None:
        from unittest import mock

        from agents.experiments.harness import collection as collection_mod
        from agents.experiments.harness import reporting as reporting_mod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "agents" / "llm_configs" / "test-a.json",
                   json.dumps({"name": "test-a", "model": "TEST-A"}))
            exp_dir = root / "out" / "hwl-test"
            _write(exp_dir / "experiment.yaml", yaml.safe_dump({
                "exp_id": "hwl-test", "models": ["test-a"], "benchmarks": ["crc32"],
                "repeats": 1, "max_iters": 5, "hw_langs": ["verilog", "spinal"],
                "layers": {"full": {"flags": [], "visibility": "extended", "adds": "full flow"}},
            }))
            with mock.patch.object(collection_mod, "collect_record", return_value={}) as collect, \
                    mock.patch.object(collection_mod, "save_record"), \
                    mock.patch.object(reporting_mod, "aggregate",
                                      return_value={"records": 0, "cells": 0, "summary": "s"}):
                code = rm.main([
                    "--exp-id", "hwl-test", "--models", "test-a", "--benchmarks", "crc32",
                    "--repeats", "1", "--workdir", str(root), "--out-root", str(root / "out"),
                    "--conda-env", "", "--collect-only", "--no-sbt-lock",
                ])
            self.assertEqual(code, 0)
            self.assertEqual(collect.call_count, 2)
            self.assertEqual(sorted(call.args[1]["hw_lang"] for call in collect.call_args_list),
                             ["spinal", "verilog"])


class CollectionTest(unittest.TestCase):
    def test_observed_language_prefers_the_context_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, fw = _fixture(Path(tmp))
            _write(fw / "01_context" / "manifest.yaml", "visibility: extended\nhw_lang: amaranth\n")
            record = rm.collect_record("e", _job(hw_lang="amaranth"), "run", run_dir, fw,
                                       {"exit_code": 0})
            self.assertEqual(record["hw_lang"], "amaranth")
            self.assertEqual(record["hw_lang_observed"], "amaranth")
            self.assertEqual(record["parse_warnings"], "")

    def test_report_and_cli_surfaces_are_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, fw = _fixture(Path(tmp), report=REPORT.replace(
                "Status: complete", "Status: complete\nHardware language: verilog"))
            record = rm.collect_record("e", _job(hw_lang="verilog"), "run", run_dir, fw,
                                       {"exit_code": 0})
            self.assertEqual(record["hw_lang_observed"], "verilog")

            run_dir2, fw2 = _fixture(Path(tmp) / "cli", stdout=STDOUT + "hw_lang=verilog\n")
            record2 = rm.collect_record("e", _job(hw_lang="verilog"), "run", run_dir2, fw2,
                                        {"exit_code": 0})
            self.assertEqual(record2["hw_lang_observed"], "verilog")

    def test_absent_marker_means_default_and_no_artifacts_stay_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, fw = _fixture(Path(tmp))
            # A legacy job never scheduled a language: no warning may appear.
            record = rm.collect_record("e", _job(), "run", run_dir, fw, {"exit_code": 0})
            self.assertEqual(record["hw_lang"], "spinal")
            self.assertEqual(record["hw_lang_observed"], "spinal")
            self.assertEqual(record["parse_warnings"], "")

            empty = Path(tmp) / "empty"
            empty.mkdir()
            dead = rm.collect_record("e", _job(), "run", empty / "run", empty / "fw",
                                     {"exit_code": 1})
            self.assertEqual(dead["hw_lang_observed"], "unknown")

    def test_scheduled_and_observed_mismatch_is_loud(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, fw = _fixture(Path(tmp))
            _write(fw / "01_context" / "manifest.yaml", "hw_lang: amaranth\n")
            record = rm.collect_record("e", _job(hw_lang="verilog"), "run", run_dir, fw,
                                       {"exit_code": 0})
            self.assertEqual(record["hw_lang"], "verilog")
            self.assertEqual(record["hw_lang_observed"], "amaranth")
            self.assertIn("hw_lang mismatch", record["parse_warnings"])

    def test_loop_ledger_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, fw = _fixture(Path(tmp))
            _write(fw / "12_review" / "optimization_rounds.yaml", yaml.safe_dump(LOOP_LEDGER))
            record = rm.collect_record("e", _job(), "run", run_dir, fw, {"exit_code": 0})
            self.assertTrue(record["loop_ledger"])
            self.assertEqual(record["loop_rounds_total"], 3)
            self.assertEqual(record["loop_rounds_measured"], 2)
            self.assertEqual(record["loop_best_round"], 1)
            self.assertEqual(record["loop_final_round"], 2)
            self.assertEqual(record["loop_first_speedup_x100"], 120)
            self.assertEqual(record["loop_best_speedup_x100"], 200)
            self.assertEqual(record["loop_gain_speedup_x100"], 80)
            self.assertEqual(record["loop_first_cfu_lut"], 100.0)
            self.assertEqual(record["loop_best_cfu_lut"], 150.0)
            self.assertEqual(record["loop_gain_cfu_lut"], 50.0)
            self.assertEqual([item["round"] for item in record["loop_rounds"]], [0, 1, 2])
            self.assertEqual(record["parse_warnings"], "")

    def test_missing_ledger_is_not_a_zero_gain_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, fw = _fixture(Path(tmp))
            record = rm.collect_record("e", _job(), "run", run_dir, fw, {"exit_code": 0})
            self.assertFalse(record["loop_ledger"])
            self.assertEqual(record["loop_rounds"], [])
            self.assertIsNone(record["loop_gain_speedup_x100"])
            self.assertIsNone(record["loop_best_speedup_x100"])

    def test_foreign_evidence_decides_neither_language_nor_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, fw = _fixture(Path(tmp))
            _write(fw / "01_context" / "manifest.yaml", "hw_lang: amaranth\n")
            _write(fw / "12_review" / "optimization_rounds.yaml", yaml.safe_dump(LOOP_LEDGER))
            meta = {"exit_code": 1, "wall_seconds": 1.0,
                    "started_at": "2026-12-08T15:00:00+00:00",
                    "finished_at": "2026-12-08T15:01:00+00:00"}
            # The attempt itself reported nothing and the artifacts predate it.
            _write(run_dir / "stdout.log", "[DISCOVER 8/8] analyze workload ... FAIL\n")
            old = datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc).timestamp()
            for name in ("run.yaml", "report.md"):
                os.utime(fw / name, (old, old))
            record = rm.collect_record("e", _job(hw_lang="verilog"), "run", run_dir, fw, meta)
            self.assertTrue(record["stale_evidence_ignored"])
            self.assertEqual(record["hw_lang"], "verilog")
            self.assertEqual(record["hw_lang_observed"], "unknown")
            self.assertFalse(record["loop_ledger"])
            self.assertEqual(record["loop_rounds"], [])


def _record(**over) -> dict:
    record = {
        "exp_id": "e", "run_name": "r", "run_id": "r", "model_config": "test-a",
        "model": "TEST-A", "benchmark": "crc32", "suite": "embench-iot", "repeat": 1,
        "max_iters": 5, "status": "complete", "exit_code": 0, "stopped_at": "",
        "attempt_index": 2, "pass_at_1": 0, "pass_at_3": 1, "pass_at_5": 1,
        "sim_ok": True, "reference_cycles": 1000, "cfu_cycles": 500, "speedup_x100": 200,
        "measurement_protocol": "cold_single_invocation_v1",
        "performance_valid": True, "current_performance": {"performance_valid": True,
                                                            "candidate_matches": True,
                                                            "speedup_x100": 200},
        "token_total": 100, "wall_seconds": 60, "infra": {"infra": False},
        "failure": None, "episodes": [], "terminal": True,
    }
    record.update(over)
    return record


class AggregateTest(unittest.TestCase):
    def _aggregate(self, records: list[dict]) -> tuple[Path, dict]:
        tmp = tempfile.mkdtemp()
        exp_dir = Path(tmp) / "exp"
        for record in records:
            _write(exp_dir / "runs" / record["run_name"] / "record.json", json.dumps(record))
        result = rm.aggregate(exp_dir, {"exp_id": "e"}, bootstrap_iters=20)
        return exp_dir, result

    def test_languages_never_pool_into_one_cell(self) -> None:
        records = [
            _record(run_name="v", hw_lang="verilog", hw_lang_observed="verilog"),
            _record(run_name="s", hw_lang="spinal", hw_lang_observed="spinal", speedup_x100=300,
                    current_performance={"performance_valid": True, "candidate_matches": True,
                                         "speedup_x100": 300}),
        ]
        exp_dir, result = self._aggregate(records)
        self.assertEqual(result["records"], 2)
        self.assertEqual(result["cells"], 2)
        with (exp_dir / "results" / "pass_at_k.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(sorted(row["hw_lang"] for row in rows), ["spinal", "verilog"])
        self.assertTrue(all(row["runs"] == "1" for row in rows))
        with (exp_dir / "results" / "runs.csv").open() as handle:
            run_rows = {row["run_name"]: row for row in csv.DictReader(handle)}
        self.assertEqual(run_rows["v"]["hw_lang"], "verilog")
        self.assertEqual(run_rows["v"]["hw_lang_observed"], "verilog")
        summary = (exp_dir / "results" / "summary.md").read_text()
        self.assertIn("## Hardware language comparison", summary)
        self.assertIn("| model | benchmark | spinal | verilog |", summary)
        self.assertIn("hardware languages: spinal, verilog", summary)

    def test_observed_language_wins_over_the_scheduled_one(self) -> None:
        records = [_record(run_name="m", hw_lang="verilog", hw_lang_observed="amaranth")]
        exp_dir, result = self._aggregate(records)
        self.assertEqual(result["cells"], 1)
        with (exp_dir / "results" / "pass_at_k.csv").open() as handle:
            self.assertEqual(next(csv.DictReader(handle))["hw_lang"], "amaranth")

    def test_pre_language_archive_keeps_one_cell_and_its_headers(self) -> None:
        exp_dir, result = self._aggregate([_record(run_name="a"), _record(run_name="b", repeat=2)])
        self.assertEqual(result["cells"], 1)
        with (exp_dir / "results" / "runs.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual({row["hw_lang"] for row in rows}, {"spinal"})
        self.assertEqual({row["hw_lang_observed"] for row in rows}, {"unknown"})
        summary = (exp_dir / "results" / "summary.md").read_text()
        self.assertNotIn("## Hardware language comparison", summary)
        self.assertNotIn("hw_lang |", summary)
        self.assertIn("| model | benchmark | runs | complete | pass@1 |", summary)

    def test_loop_section_appears_only_with_a_ledger(self) -> None:
        with_ledger = _record(run_name="l", loop_ledger=True, loop_rounds_measured=2,
                              loop_first_speedup_x100=120, loop_best_speedup_x100=200,
                              loop_gain_speedup_x100=80.0, loop_gain_cfu_lut=50.0)
        exp_dir, _ = self._aggregate([with_ledger])
        summary = (exp_dir / "results" / "summary.md").read_text()
        self.assertIn("## Loop rounds", summary)
        self.assertIn("not final-candidate performance", summary)
        with (exp_dir / "results" / "pass_at_k.csv").open() as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row["loop_runs"], "1")
        self.assertEqual(row["loop_gain_speedup_x100_median"], "80.00")

        plain_dir, _ = self._aggregate([_record(run_name="p")])
        self.assertNotIn("## Loop rounds", (plain_dir / "results" / "summary.md").read_text())

    def test_legacy_four_tuple_cells_are_still_readable(self) -> None:
        cell = metrics.cell_metrics([], bootstrap_iters=10)
        lines = "\n".join(reporting._ablation_summary_lines(
            [(name, "m", "b", cell) for name in layers.ABLATION_LADDER],
            {"ablation_scheme": layers.ABLATION_SCHEME}))
        self.assertIn("| model | benchmark | l0-none | l1-isa | l2-vis | l3-devconf | l4-ir |", lines)
        self.assertNotIn("hw_lang", lines)


class LoopMetricsTest(unittest.TestCase):
    def test_cell_loop_statistics(self) -> None:
        records = [
            _record(loop_ledger=True, loop_rounds_measured=2, loop_first_speedup_x100=120,
                    loop_best_speedup_x100=200, loop_gain_speedup_x100=80.0, loop_gain_cfu_lut=50.0),
            _record(loop_ledger=True, loop_rounds_measured=4, loop_first_speedup_x100=100,
                    loop_best_speedup_x100=300, loop_gain_speedup_x100=200.0, loop_gain_cfu_lut=10.0),
            _record(),
        ]
        row = metrics.cell_metrics(records, bootstrap_iters=10)
        self.assertEqual(row["loop_runs"], 2)
        self.assertEqual(row["loop_rounds_measured_mean"], 3)
        self.assertEqual(row["loop_first_speedup_x100_median"], 110)
        self.assertEqual(row["loop_best_speedup_x100_median"], 250)
        self.assertEqual(row["loop_gain_speedup_x100_median"], 140)
        self.assertEqual(row["loop_gain_cfu_lut_median"], 30)
        self.assertEqual(row["loop_warning"], "")

    def test_mixed_protocols_never_pool_loop_rounds(self) -> None:
        records = [
            _record(loop_ledger=True, loop_rounds_measured=2, loop_gain_speedup_x100=80),
            _record(loop_ledger=True, loop_rounds_measured=2, loop_gain_speedup_x100=200,
                    measurement_protocol="legacy"),
        ]
        row = metrics.cell_metrics(records, bootstrap_iters=10)
        self.assertEqual(row["loop_runs"], 2)
        self.assertIsNone(row["loop_gain_speedup_x100_median"])
        self.assertIn("different measurement protocols", row["loop_warning"])


if __name__ == "__main__":
    unittest.main()
