"""Offline contracts for the parallel cfubench benchmark coordinator."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from cfubench import (
    __main__ as cli, benchmark, docker_grade, embench, opencode,
    platform_snapshot, runs, storage,
)


class FakeProcess:
    def __init__(self, pid, *, ticks, exit_code, on_exit):
        self.pid = pid
        self.ticks = ticks
        self.exit_code = exit_code
        self.on_exit = on_exit
        self.polls = 0
        self.done = False
        self.alive = True
        self.signals = []

    def poll(self):
        self.polls += 1
        if self.polls >= self.ticks and not self.done:
            self.done = True
            self.alive = False
            if self.on_exit is not None:
                self.on_exit()
            return self.exit_code
        return None if not self.done else self.exit_code

    def wait(self, timeout=None):
        return self.poll() or 0


class BenchmarkRunnerTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        patch = mock.patch.object(runs, "RUNS", self.base / "agents/generated/cfubench")
        patch.start()
        self.addCleanup(patch.stop)

    def args(self, *extra, preset=False):
        base = [
            "benchmark",
            "--model",
            "local/fake",
            "--image",
            "cfubench/solver:test",
            "--no-progress",
        ]
        if preset:
            base += ["--preset", "mini"]
        return cli.parser().parse_args(base + list(extra))

    def fake_spawn(self, scripts=None):
        scripts = scripts or {}
        spawned = []
        state = {"active": 0, "max_active": 0}

        def spawn(argv, **kwargs):
            run_id = argv[argv.index("--run-id") + 1]
            task = argv[argv.index("--task") + 1]
            script = scripts.get(task, {})
            root = runs.run_dir(run_id)
            root.mkdir(mode=0o700, parents=True)
            if script.get("create_dirs", True):
                for folder in ("scratch", "home"):
                    (root / folder).mkdir(mode=0o700, exist_ok=True)
                (root / "scratch" / "cache.bin").write_bytes(b"x" * 16)
                (root / "home" / "config").write_text("cache\n")
            events = script.get("events")
            if events is None:
                events = [
                    {"type": "step_start", "timestamp": 1},
                    {"type": "tool_use", "timestamp": 2,
                     "part": {"tool": "shell", "state": {"status": "completed"}}},
                    {"type": "step_finish", "timestamp": 3,
                     "part": {"reason": "tool-calls",
                              "tokens": {"input": 10, "output": 2, "reasoning": 0,
                                         "cache": {"read": 5, "write": 0}}}},
                ]
            if isinstance(events, list):
                events = "".join(json.dumps(item) + "\n" for item in events)
            (root / "events.jsonl").write_text(events)
            agent = script.get("agent", {"status": "completed", "exit_code": 0, "elapsed_ms": 100})
            if agent is not None:
                (root / "agent.json").write_text(json.dumps(agent))
            if script.get("submission", True):
                receipt = {"candidate_digest": f"sha256:candidate-{task}",
                           "task_digest": f"sha256:task-{task}"}
                (root / "submission.json").write_text(json.dumps(
                    {"receipt": receipt, "sources": {}}
                ))
            report = script.get("report", self.default_report())
            if report is not None:
                report = dict(report)
                report.setdefault(
                    "evaluation_id",
                    "bench_" + hashlib.md5(task.encode()).hexdigest(),
                )
                report.setdefault("candidate_digest", f"sha256:candidate-{task}")
                report.setdefault("task_digest", f"sha256:task-{task}")
                report.setdefault("cost_backend", "yosys")
                (root / f"{report['evaluation_id']}.json").write_text(json.dumps(report))
            usage = script.get("usage", {
                "calls": 7, "input_tokens": 100, "cached_input_tokens": 20,
                "output_tokens": 10, "total_tokens": 110, "errors": 0,
                "budget_exhausted": False, "exhausted_reason": "",
            })
            if usage is not None:
                (root / "llm_usage.json").write_text(json.dumps({"usage": usage}))
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])

            def on_exit():
                state["active"] -= 1

            proc = FakeProcess(
                40000 + len(spawned),
                ticks=script.get("ticks", 2),
                exit_code=script.get("exit_code", 0),
                on_exit=on_exit,
            )
            spawned.append((argv, kwargs, proc))
            return proc

        return spawn, state, spawned

    @staticmethod
    def default_report():
        return {
            "status": "passed",
            "stage": None,
            "reason": None,
            "gates": {
                "reference": {"ok": True, "cycles": 200},
                "sim": {
                    "ok": True, "correctness_ok": True, "timing_ok": True,
                    "reference_cycles": 200, "cfu_cycles": 100, "speedup_x100": 200,
                },
                "cost": {
                    "ok": True, "backend": "yosys", "num_cells": 500,
                    "max_yosys_cells": 100000,
                },
            },
        }

    def dispatch_with_mocks(self, args, spawn, *, storage_mock=True):
        patches = [
            mock.patch.object(platform_snapshot, "ensure_snapshot",
                              return_value=SimpleNamespace(digest="sha256:platform", root=self.base)),
            mock.patch.object(opencode, "docker_image_digest", return_value="sha256:image"),
            mock.patch.object(benchmark, "POLL_INTERVAL", 0.001),
        ]
        if storage_mock:
            patches.append(mock.patch.object(storage, "remove_evaluation_workspace", return_value=True))
        stack = contextlib.ExitStack()
        for patch in patches:
            stack.enter_context(patch)
        return stack

    def test_cli_defaults_and_mutually_exclusive_selection(self):
        args = cli.parser().parse_args(["benchmark", "--model", "local/fake"])
        self.assertIsNone(args.preset)
        self.assertEqual(args.tasks, None)
        self.assertEqual(args.image, "cfubench/solver:p2")
        self.assertEqual(args.jobs, 1)
        self.assertEqual(args.repeats, 1)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.parser().parse_args([
                "benchmark", "--preset", "mini", "--tasks", "crc32",
                "--model", "local/fake",
            ])
        preset, tasks, weights = benchmark.select_tasks(
            cli.parser().parse_args(["benchmark", "--model", "local/fake"])
        )
        self.assertEqual(preset, "mini")
        self.assertEqual(tasks, list(embench.MINI_TASKS))
        self.assertEqual(weights, embench.MINI_WEIGHTS)

    def test_plan_generates_run_ids_repeats_and_rejects_collisions(self):
        args = SimpleNamespace(repeats=1, batch_id="fixed-test")
        batch_id, batch_dir, jobs = benchmark.make_plan(
            args, ["crc32", "tarfind"], now=time.gmtime(0)
        )
        self.assertEqual(batch_id, "fixed-test")
        self.assertEqual(batch_dir, runs.run_dir("fixed-test-batch"))
        self.assertEqual([job.run_id for job in jobs],
                         ["fixed-test-crc32", "fixed-test-tarfind"])
        args = SimpleNamespace(repeats=2, batch_id="repeat-test")
        _batch_id, _batch_dir, jobs = benchmark.make_plan(args, ["crc32"])
        self.assertEqual([job.run_id for job in jobs],
                         ["repeat-test-crc32-r01", "repeat-test-crc32-r02"])
        (runs.RUNS / "collision-crc32").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "already exists"):
            benchmark.make_plan(SimpleNamespace(repeats=1, batch_id="collision"), ["crc32"])
        with self.assertRaisesRegex(ValueError, "batch-id"):
            benchmark.make_plan(SimpleNamespace(repeats=1, batch_id="bad.id"), ["crc32"])
        with mock.patch.object(benchmark.secrets, "token_hex", return_value="abcd"):
            _batch_id, _batch_dir, jobs = benchmark.make_plan(
                SimpleNamespace(repeats=1, batch_id=None), ["crc32"], now=time.gmtime(0)
            )
        self.assertEqual(jobs[0].run_id, "bench-19700101-000000-abcd-crc32")

    def test_child_command_forwards_run_grade_options_and_image_digest(self):
        prompt = self.base / "prompt.txt"
        prompt.write_text("extra\n")
        args = cli.parser().parse_args([
            "benchmark", "--tasks", "crc32", "--model", "local/fake",
            "--image", "cfubench/solver:test", "--max-llm-calls", "7",
            "--max-total-tokens", "1000", "--allow-network", "--vivado-slots", "2",
            "--prompt-file", str(prompt), "--timeout", "99", "--grade-timeout", "77",
        ])
        spec = benchmark.JobSpec(0, "crc32", 1, "batch-crc32")
        argv = benchmark.build_child_command(args, spec, "sha256:image")
        self.assertEqual(argv[:5], [__import__("sys").executable, "-B", "-m", "cfubench", "run-and-grade"])
        self.assertIn("--task", argv)
        self.assertEqual(argv[argv.index("--task") + 1], "crc32")
        self.assertEqual(argv[argv.index("--run-id") + 1], "batch-crc32")
        self.assertEqual(argv[argv.index("--image") + 1], "sha256:image")
        self.assertEqual(argv[argv.index("--grade-timeout") + 1], "77")
        self.assertEqual(argv[argv.index("--vivado-slots") + 1], "2")
        self.assertIn("--prompt-file", argv)
        self.assertNotIn("--isolated-sim", argv)
        self.assertNotIn("--sim-slots", argv)

    def test_child_command_resolves_relative_paths(self):
        old_cwd = os.getcwd()
        os.chdir(self.base)
        self.addCleanup(os.chdir, old_cwd)
        (self.base / "rel-prompt.txt").write_text("prompt\n")
        (self.base / "rel-config.json").write_text("{}\n")
        (self.base / "rel-llm.json").write_text("{}\n")
        args = cli.parser().parse_args([
            "benchmark", "--tasks", "crc32", "--llm-config", "rel-llm.json",
            "--allow-network", "--prompt-file", "rel-prompt.txt",
            "--config", "rel-config.json",
        ])
        argv = benchmark.build_child_command(
            args, benchmark.JobSpec(0, "crc32", 1, "batch-crc32"), "sha256:image"
        )
        self.assertEqual(argv[argv.index("--prompt-file") + 1],
                         str((self.base / "rel-prompt.txt").resolve()))
        self.assertEqual(argv[argv.index("--config") + 1],
                         str((self.base / "rel-config.json").resolve()))
        self.assertEqual(argv[argv.index("--llm-config") + 1],
                         str((self.base / "rel-llm.json").resolve()))

    def test_plan_first_flag_is_forwarded_to_benchmark_children(self):
        args = self.args("--plan-first")
        spec = benchmark.JobSpec(index=0, task="crc32", repeat=1, run_id="batch-plan")
        argv = benchmark.build_child_command(args, spec, "sha256:image")
        self.assertIn("--plan-first", argv)

    def test_validation_rejects_missing_config_and_bad_vivado_slots(self):
        args = self.args("--tasks", "crc32")
        args.config = self.base / "missing.json"
        with self.assertRaisesRegex(ValueError, "config file"):
            benchmark._validate_common_args(args, ["crc32"])
        args.config = None
        args.vivado_slots = 17
        with self.assertRaisesRegex(ValueError, "vivado-slots"):
            benchmark._validate_common_args(args, ["crc32"])

    def test_parallel_dispatch_collects_summary_cleans_and_keeps_stdout_json_only(self):
        args = self.args("--tasks", "crc32,tarfind", "--jobs", "2", "--batch-id", "unit-batch")
        spawn, state, spawned = self.fake_spawn()
        stream = io.StringIO()
        stdout = io.StringIO()
        with self.dispatch_with_mocks(args, spawn), contextlib.redirect_stdout(stdout):
            result = benchmark.dispatch(
                args, spawn=spawn, stream=stream, sleep=lambda _seconds: None,
                clock=lambda: 0.0,
            )
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["schema"], benchmark.SCHEMA)
        self.assertEqual(result["counts"]["total"], 2)
        self.assertEqual(result["counts"]["passed"], 2)
        self.assertEqual([item["task"] for item in result["results"]], ["crc32", "tarfind"])
        self.assertEqual(state["max_active"], 2)
        self.assertEqual(len(spawned), 2)
        for argv, kwargs, _proc in spawned:
            self.assertEqual(argv[argv.index("--image") + 1], "sha256:image")
            self.assertEqual(kwargs["cwd"], str(embench.ROOT))
            self.assertTrue(kwargs["start_new_session"])
        self.assertEqual(result["config"]["image_digest"], "sha256:image")
        self.assertEqual(result["usage_totals"]["calls"], 14)
        self.assertTrue(result["usage_complete"])
        self.assertEqual(result["results"][0]["speedup_x100"], 200)
        self.assertEqual(result["results"][0]["num_cells"], 500)
        self.assertAlmostEqual(result["results"][0]["score"], 100 * 0.5 / 1.005)
        self.assertAlmostEqual(result["score_total"], 100 * 0.5 / 1.005)
        self.assertTrue(Path(result["result"]).is_file())
        self.assertEqual(json.loads(Path(result["result"]).read_text()), result)
        for run_id in ("unit-batch-crc32", "unit-batch-tarfind"):
            root = runs.run_dir(run_id)
            self.assertFalse((root / "scratch").exists())
            self.assertFalse((root / "home").exists())
        self.assertIn("unit-batch-crc32", stream.getvalue())
        self.assertIn("score=49.75", stream.getvalue())
        self.assertIn("total_score: 49.75", stream.getvalue())

    def test_task_and_total_scores(self):
        args = self.args("--tasks", "crc32", "--cost-backend", "vivado")
        report = self.default_report()
        report["cost_backend"] = "vivado"
        report["gates"]["cost"]["ppa"] = {
            "status": "passed", "part": "xcau25p-ffvb676-2-e",
            "target_frequency_mhz": 100.0,
            "soc": {"timing": {"setup": {"slack_ns": 1.0}, "hold": {"slack_ns": 0.01}}},
            "cfu": {"area": {"lut": 1000, "ff": 2000, "bram_36k": 0, "dsp": 0}},
        }
        score = benchmark._task_score(args, report)
        raw = 2.0
        fmax = 1000.0 / (1000.0 / 100.0 - 1.0)
        freq = min(fmax / benchmark._reference_fmax("xcau25p-ffvb676-2-e", 100.0), 1.10)
        area = 100.0 * (0.4 * 1000 / 141000 + 0.2 * 2000 / 282000)
        expected = 100.0 * (1.0 - 1.0 / (raw * freq)) / (1.0 + area / 10.0)
        self.assertAlmostEqual(score, expected)
        results = [{"task": "a", "score": 100.0, "status": "passed"},
                   {"task": "b", "score": 50.0, "status": "passed"}]
        self.assertIsNone(benchmark._score_total(results, ["a", "b"], None, final=False))
        self.assertAlmostEqual(benchmark._score_total(results, ["a", "b"], None, final=True), 75.0)
        self.assertAlmostEqual(
            benchmark._score_total(results, ["a", "b"], {"a": 3, "b": 1}, final=True), 87.5
        )

    def test_failure_statuses_and_keep_scratch(self):
        args = self.args("--tasks", "crc32,edn", "--jobs", "1", "--batch-id", "unit-fail")
        scripts = {
            "edn": {"report": None, "agent": {"status": "timeout"}, "submission": False,
                    "usage": None, "exit_code": 1},
        }
        spawn, state, _spawned = self.fake_spawn(scripts)
        with self.dispatch_with_mocks(args, spawn):
            result = benchmark.dispatch(
                args, spawn=spawn, stream=io.StringIO(), sleep=lambda _seconds: None,
                clock=lambda: 0.0,
            )
        self.assertEqual(state["max_active"], 1)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["counts"]["passed"], 1)
        self.assertEqual(result["counts"]["timeout"], 1)
        self.assertEqual(result["results"][1]["status"], "timeout")
        self.assertIsNone(result["results"][1]["report"])
        self.assertFalse(result["usage_complete"])
        args = self.args("--tasks", "crc32", "--batch-id", "unit-keep", "--keep-scratch")
        spawn, _state, _spawned = self.fake_spawn()
        with mock.patch.object(storage, "remove_evaluation_workspace") as remove_eval:
            with self.dispatch_with_mocks(args, spawn, storage_mock=False):
                result = benchmark.dispatch(
                    args, spawn=spawn, stream=io.StringIO(), sleep=lambda _seconds: None,
                    clock=lambda: 0.0,
                )
        remove_eval.assert_not_called()
        self.assertFalse(result["results"][0]["cleaned"])
        self.assertTrue((runs.run_dir("unit-keep-crc32") / "scratch").exists())

    def test_budget_exhaustion_and_resolved_model_are_reported(self):
        args = cli.parser().parse_args([
            "benchmark", "--tasks", "crc32", "--llm-config", "fake-config",
            "--allow-network", "--image", "cfubench/solver:test",
            "--no-progress", "--batch-id", "unit-budget",
        ])
        scripts = {
            "crc32": {
                "report": None,
                "agent": {"status": "agent_error", "exit_code": 1},
                "submission": False,
                "exit_code": 1,
                "usage": {
                    "calls": 2, "input_tokens": 10, "cached_input_tokens": 0,
                    "output_tokens": 1, "total_tokens": 11,
                    "budget_exhausted": True,
                    "exhausted_reason": "max_total_tokens reached",
                },
            },
        }
        spawn, _state, _spawned = self.fake_spawn(scripts)
        with mock.patch.object(benchmark.llm_config, "load_config",
                               return_value={"model": "resolved-model"}), \
             self.dispatch_with_mocks(args, spawn):
            result = benchmark.dispatch(
                args, spawn=spawn, stream=io.StringIO(), sleep=lambda _seconds: None,
                clock=lambda: 0.0,
            )
        self.assertEqual(result["config"]["model"], "resolved-model")
        self.assertEqual(result["results"][0]["status"], "agent_error")
        self.assertEqual(result["results"][0]["reason"], "budget_exhausted")
        self.assertEqual(result["results"][0]["error"], "max_total_tokens reached")
        self.assertTrue(result["results"][0]["budget_exhausted"])
        self.assertFalse(result["results"][0]["forced_grade"])
        self.assertEqual(result["results"][0]["grade_trigger"], "budget_exhausted")

    def test_soft_landed_task_keeps_score_and_over_budget_annotation(self):
        args = self.args("--tasks", "crc32", "--batch-id", "unit-soft")
        report = self.default_report()
        report.update({
            "forced_grade": True,
            "budget_exhausted": True,
            "grade_trigger": "budget_exhausted",
        })
        scripts = {
            "crc32": {
                "report": report,
                "usage": {
                    "calls": 7, "input_tokens": 100, "cached_input_tokens": 20,
                    "output_tokens": 10, "total_tokens": 110, "errors": 0,
                    "budget_exhausted": True, "exhausted_reason": "max_total_tokens reached",
                },
            },
        }
        spawn, _state, _spawned = self.fake_spawn(scripts)
        stream = io.StringIO()
        with self.dispatch_with_mocks(args, spawn):
            result = benchmark.dispatch(
                args, spawn=spawn, stream=stream, sleep=lambda _seconds: None,
                clock=lambda: 0.0,
            )
        record = result["results"][0]
        self.assertEqual(record["status"], "passed")
        self.assertAlmostEqual(record["score"], 100 * 0.5 / 1.005)
        self.assertTrue(record["budget_exhausted"])
        self.assertTrue(record["forced_grade"])
        self.assertEqual(record["grade_trigger"], "budget_exhausted")
        self.assertIn("score=49.75", stream.getvalue())

    def test_run_and_grade_platform_drift_skips_image_label_and_uses_digest(self):
        args = cli.parser().parse_args([
            "run-and-grade", "--task", "crc32", "--hw-lang", "verilog",
            "--model", "local/fake", "--image", "solver:test",
            "--run-id", "drift-unit", "--allow-platform-drift",
        ])
        report = {
            "evaluation_id": "bench_" + "b" * 32,
            "status": "passed",
            "gates": {},
        }
        with mock.patch.object(
                platform_snapshot, "ensure_snapshot",
                return_value=SimpleNamespace(digest="sha256:platform", root=self.base)
        ), mock.patch.object(
                opencode, "docker_image_digest", return_value="sha256:image"
        ) as digest, mock.patch.object(cli, "run_managed"), mock.patch.object(
                runs, "seal", return_value={"candidate_digest": "sha256:candidate"}
        ), mock.patch.object(docker_grade, "grade", return_value=report) as grade:
            result = cli.dispatch(args)
        self.assertEqual(result["status"], "passed")
        digest.assert_called_once_with("solver:test", platform_digest=None)
        self.assertEqual(grade.call_args.kwargs["image"], "sha256:image")
        self.assertTrue(grade.call_args.kwargs["allow_platform_drift"])

    def test_preflight_failure_does_not_create_batch_dir_or_spawn(self):
        args = self.args("--tasks", "crc32", "--batch-id", "preflight-fail")
        plan = (
            "preflight-fail",
            self.base / "preflight-fail-batch",
            [benchmark.JobSpec(0, "crc32", 1, "preflight-fail-crc32")],
        )
        spawn, _state, spawned = self.fake_spawn()
        with mock.patch.object(benchmark, "select_tasks", return_value=(None, ["crc32"], None)), \
             mock.patch.object(benchmark, "make_plan", return_value=plan), \
             mock.patch.object(platform_snapshot, "ensure_snapshot",
                               return_value=SimpleNamespace(digest="sha256:platform")), \
             mock.patch.object(opencode, "docker_image_digest",
                               side_effect=ValueError("bad image")):
            with self.assertRaisesRegex(ValueError, "bad image"):
                benchmark.dispatch(args, spawn=spawn)
        self.assertFalse(plan[1].exists())
        self.assertEqual(spawned, [])

    def test_dispatch_cancellation_marks_partial_summary(self):
        args = self.args("--tasks", "crc32", "--batch-id", "cancel-unit")
        holder = {}

        def spawn(argv, **kwargs):
            run_id = argv[argv.index("--run-id") + 1]
            root = runs.run_dir(run_id)
            root.mkdir(mode=0o700, parents=True)
            (root / "events.jsonl").write_text("")

            class CancelProcess:
                pid = 7777

                def __init__(self):
                    self.alive = True

                def poll(self):
                    return None if self.alive else -2

                def wait(self, timeout=None):
                    return -2

            proc = CancelProcess()
            holder["proc"] = proc
            os.kill(os.getpid(), signal.SIGINT)
            return proc

        def killpg(pid, sig):
            if sig in (signal.SIGINT, signal.SIGKILL):
                holder["proc"].alive = False

        with self.dispatch_with_mocks(args, spawn), \
             mock.patch.object(benchmark.os, "killpg", side_effect=killpg):
            result = benchmark.dispatch(
                args, spawn=spawn, stream=io.StringIO(), sleep=lambda _seconds: None,
                clock=lambda: 0.0,
            )
        self.assertTrue(result["cancelled"])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["counts"]["cancelled"], 1)
        self.assertEqual(result["results"][0]["status"], "cancelled")

    def test_event_tail_streams_partial_lines_and_counts(self):
        path = self.base / "events.jsonl"
        first = json.dumps({"type": "step_start", "timestamp": 1})
        second = json.dumps({
            "type": "tool_use", "timestamp": 2,
            "part": {"tool": "shell", "state": {"status": "completed"}},
        })
        path.write_bytes((first + "\n" + second[:20]).encode())
        tail = benchmark.EventTail(path)
        tail.poll()
        self.assertEqual((tail.steps, tail.tool_calls), (1, 0))
        self.assertEqual(tail.phase(), "model")
        path.write_bytes(path.read_bytes() + (second[20:] + "\n" + json.dumps({
            "type": "step_finish", "timestamp": 3,
            "part": {"reason": "tool-calls",
                     "tokens": {"input": 10, "output": 2, "reasoning": 1,
                                "cache": {"read": 5, "write": 1}}},
        }) + "\n" + '{"not":"json"}\n' + json.dumps({
            "type": "step_finish", "timestamp": 4, "part": {"reason": "stop"},
        }) + "\n").encode())
        tail.poll()
        self.assertEqual((tail.steps, tail.tool_calls, tail.steps_finished), (1, 1, 2))
        self.assertEqual(tail.tool_counts["shell"], 1)
        self.assertEqual(tail.live_tokens(), 19)
        self.assertEqual(tail.phase(), "finishing")
        self.assertEqual(tail.last_at_ms, 4)

    def test_progress_renderer_plain_and_tqdm_modes(self):
        stream = io.StringIO()
        renderer = benchmark.ProgressRenderer(2, 1, enabled=False, stream=stream)
        renderer.set_overall(1, {"passed": 1, "failed": 0, "infra_error": 0})
        renderer.set_slot(0, "slot-one")
        renderer.set_slot(0, "slot-one")
        renderer.set_slot(0, "slot-two")
        renderer.clear_slot(0)
        renderer.line("done")
        renderer.close()
        text = stream.getvalue()
        self.assertEqual(text.count("slot-one"), 1)
        self.assertIn("slot-two", text)
        self.assertIn("done", text)
        bar_stream = io.StringIO()
        renderer = benchmark.ProgressRenderer(1, 1, enabled=True, stream=bar_stream)
        renderer.set_overall(1, {"passed": 1})
        renderer.set_slot(0, "running")
        renderer.line("finished")
        renderer.close()
        if renderer._tqdm is not None:
            self.assertIn("finished", bar_stream.getvalue())

    def test_stop_active_sends_int_then_kill(self):
        spec = benchmark.JobSpec(0, "crc32", 1, "run")
        stable = FakeProcess(1, ticks=1, exit_code=0, on_exit=None)
        stable.alive = True
        stable.done = False
        stable.polls = 0
        stable.ticks = 100  # poll stays None without signals

        def stable_poll():
            return None if not stable.signals else 0

        stable.poll = stable_poll
        states = {"a": benchmark.JobState(spec=spec, proc=stable)}

        def killpg(pid, sig):
            stable.signals.append(sig)

        with mock.patch.object(benchmark.os, "killpg", side_effect=killpg):
            benchmark._stop_active(states, grace=1, clock=lambda: 0, sleep=lambda _seconds: None)
        self.assertEqual(stable.signals, [signal.SIGINT])

        stubborn = SimpleNamespace(pid=2, alive=True, signals=[])
        stubborn.poll = lambda: None if stubborn.alive else 0
        stubborn.wait = lambda timeout=None: 0
        ticks = iter([0, 2])
        clock = lambda: next(ticks, 2)

        def killpg_stubborn(pid, sig):
            stubborn.signals.append(sig)
            if sig == signal.SIGKILL:
                stubborn.alive = False

        states = {"b": benchmark.JobState(spec=spec, proc=stubborn)}
        with mock.patch.object(benchmark.os, "killpg", side_effect=killpg_stubborn):
            benchmark._stop_active(states, grace=1, clock=clock, sleep=lambda _seconds: None)
        self.assertEqual(stubborn.signals, [signal.SIGINT, signal.SIGKILL])

    def test_storage_cleanup_is_safe_and_keeps_vivado_evidence(self):
        tree = self.base / "tree"
        (tree / "sub").mkdir(parents=True)
        (tree / "sub" / "file").write_text("x")
        (tree / "sub" / "file").chmod(0o444)
        (tree / "sub").chmod(0o555)
        outside = self.base / "outside"
        outside.write_text("keep")
        (tree / "link").symlink_to(outside)
        tree.chmod(0o555)
        storage.rmtree(tree)
        self.assertFalse(tree.exists())
        self.assertEqual(outside.read_text(), "keep")

        root = self.base / "run"
        for folder in ("scratch", "home", "work"):
            (root / folder).mkdir(parents=True)
        (root / "scratch" / "big").write_text("x")
        (root / "home" / "cache").write_text("x")
        (root / "opencode-proxy.json").write_text("{}")
        (root / "work" / "keep").write_text("keep")
        storage.clean_heavy(root)
        self.assertFalse((root / "scratch").exists())
        self.assertFalse((root / "home").exists())
        self.assertFalse((root / "opencode-proxy.json").exists())
        self.assertEqual((root / "work" / "keep").read_text(), "keep")

        runs_root = self.base / "evals"
        eval_id = "bench_" + "a" * 32
        (runs_root / eval_id / "grade_vivado").mkdir(parents=True)
        self.assertFalse(storage.remove_evaluation_workspace(
            runs_root, eval_id, cost_backend="vivado"
        ))
        self.assertTrue((runs_root / eval_id).exists())
        self.assertTrue(storage.remove_evaluation_workspace(
            runs_root, eval_id, cost_backend="yosys"
        ))
        self.assertFalse((runs_root / eval_id).exists())
        self.assertFalse(storage.remove_evaluation_workspace(
            runs_root, "../escape", cost_backend="yosys"
        ))


if __name__ == "__main__":
    unittest.main()
