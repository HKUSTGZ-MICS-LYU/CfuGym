"""Fast offline contracts for the P3 Zone B worker and Zone J judge."""

import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from cfubench import docker_grade, embench, runs
from cfubench.worker import grade_worker


class GradeWorkerTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()

    def test_software_command_and_overlay_settings(self):
        job = {
            "hw_lang": "spinal", "task": "crc32", "march": "rv32imc_zicsr_zifencei",
            "reference_cflags": ["-DEMBENCH_NAME=crc32", "-std=gnu11"],
            "cfu_cflags": ["-DEMBENCH_NAME=crc32", "-DUSE_AGENT_CFU", "-std=gnu11"],
            "extra_support_c": ["huffbench_harness.c"],
        }
        reference = grade_worker.software_command(job, "agents/generated/grade/workspace/embench_crc32/reference", "reference")
        cfu = grade_worker.software_command(job, "agents/generated/grade/workspace/embench_crc32/cfu", "cfu")
        self.assertIn("MAIN=../agents/generated/grade/workspace/embench_crc32/reference/embench_main", reference)
        source_arg = next(item for item in reference if item.startswith("EXTRA_SOURCES="))
        self.assertTrue(source_arg.startswith(
            "EXTRA_SOURCES=../agents/generated/grade/workspace/embench_crc32/reference/src/*.c "
            "../agents/generated/grade/workspace/embench_crc32/reference/support/beebsc.c"
        ))
        self.assertIn("huffbench_harness.c", cfu[cfu.index("compile") - 3])
        self.assertTrue(any("-DUSE_AGENT_CFU" in item for item in cfu))
        self.assertIn("-mno-relax", " ".join(reference))
        self.assertIn("-DUSE_GP", " ".join(reference))
        self.assertIn("set Compile/unmanagedSourceDirectories", " ".join(
            grade_worker._overlay_settings(job, "agents/generated/grade/workspace/design")))
        verilog = dict(job, hw_lang="verilog")
        self.assertEqual(grade_worker._overlay_settings(verilog, "x"), [])
        script = grade_worker._yosys_script(
            [Path("/scratch/repo/cfu.v")], "AgentCfu", Path("/grade/out/yosys")
        )
        self.assertIn("read_verilog -sv /scratch/repo/cfu.v", script)
        self.assertIn("tee -o /grade/out/yosys/stat.json stat -json -top AgentCfu", script)

    def test_worker_orchestrates_and_emits_observations_with_stub_runner(self):
        platform = self.base / "platform"
        platform.mkdir()
        (platform / "build.sbt").write_text("// platform\n")
        input_dir = self.base / "input"
        for path in ("design", "reference", "cfu"):
            (input_dir / path).mkdir(parents=True)
        (input_dir / "design/AgentCfuVerilog.v").write_text("module AgentCfuVerilog; endmodule\n")
        (input_dir / "reference/src").mkdir()
        (input_dir / "cfu/src").mkdir()
        job = {
            "schema": "grade-input/1", "task": "crc32", "hw_lang": "verilog",
            "cost_backend": "yosys", "target_frequency_mhz": 100,
            "max_yosys_cells": 100, "eda_timeout": 10, "march": "rv32imc_zicsr_zifencei",
            "verification": "bench_verify", "step_timeouts": {},
            "gen_flags": ["--system-frequency", "100000000", "--mico-agent-cfu"],
            "datapath_flags": [], "reference_cflags": ["-DEMBENCH_NAME=crc32"],
            "cfu_cflags": ["-DEMBENCH_NAME=crc32", "-DUSE_AGENT_CFU"],
            "extra_support_c": [], "export_soc_rtl": False,
        }
        (input_dir / "job.json").write_text(json.dumps(job))
        calls = []
        sim_workspaces = {}

        def fake_step(name, argv, *, cwd, timeout, out_dir, scratch_dir, env):
            calls.append(name)
            if name in ("reference_sim", "cfu_sim"):
                sim_workspaces[name] = env.get("SPINALSIM_WORKSPACE")
            if name == "reference_sim":
                text = "CFU_AGENT_PROFILE crc32=1000\nEMBENCH_VERIFY_PASS benchmark=crc32 verify=1 result=42\n"
            elif name == "cfu_sim":
                text = ("CFU_AGENT_PROFILE crc32=500\n"
                        "EMBENCH_CFU_STATUS benchmark=crc32 flags=0 protocol=sticky_csr_801_v1\n"
                        "EMBENCH_VERIFY_PASS benchmark=crc32 verify=1 result=42\n")
            else:
                text = ""
            if name == "gen_agent_cfu":
                command = " ".join(argv)
                rtl = Path(command.split("--out-dir ", 1)[1].split()[0])
                rtl.mkdir(parents=True, exist_ok=True)
                (rtl / "AgentCfu.v").write_text("module AgentCfu; endmodule\n")
            if name == "yosys":
                out = Path(out_dir) / "yosys"
                out.mkdir(parents=True, exist_ok=True)
                (out / "stat.json").write_text(json.dumps({
                    "modules": {"\\AgentCfu": {"num_cells": 10}},
                }))
            return {"status": "ok", "returncode": 0, "timed_out": False,
                    "elapsed_ms": 1, "log_relpath": f"logs/{name}.log",
                    "log_truncated": False}, text

        with mock.patch.object(grade_worker, "_run_step", side_effect=fake_step):
            observations = grade_worker.run_worker(
                input_dir=input_dir, out_dir=self.base / "out", platform_dir=platform,
                scratch_dir=self.base / "scratch", home_dir=self.base / "home",
            )
        self.assertEqual(calls, [
            "reference_sw", "reference_sim", "soc_gen", "cfu_sw", "cfu_sim",
            "gen_agent_cfu", "yosys",
        ])
        self.assertEqual(observations["reference"]["profile_cycles"], 1000)
        self.assertEqual(observations["cfu"]["verify_line"]["result"], 42)
        self.assertEqual(observations["cfu"]["cfu_status"]["flags"], 0)
        self.assertEqual(observations["yosys"]["num_cells"], 10)
        self.assertTrue((self.base / "out/observations.json").is_file())
        self.assertNotEqual(sim_workspaces["reference_sim"], sim_workspaces["cfu_sim"])


class JudgeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.task = embench.Task("crc32", "verilog", "yosys", max_yosys_cells=100)
        self.job = {"hw_lang": "verilog", "cost_backend": "yosys"}
        self.out = self.base / "out"
        (self.out / "yosys").mkdir(parents=True)
        (self.out / "yosys/stat.json").write_text(json.dumps({
            "modules": {"\\AgentCfu": {"num_cells": 10}},
        }))

    def observations(self, *, ref_cycles=1000, cfu_cycles=900, ref_result=42,
                     cfu_result=42, status="flags=0", cfu_step="ok", yosys_step="ok"):
        return {
            "schema": "grade-observations/1",
            "task": "crc32",
            "hw_lang": "verilog",
            "steps": {
                "reference_sw": {"status": "ok"},
                "reference_sim": {"status": "ok"},
                "soc_gen": {"status": "ok"},
                "cfu_sw": {"status": "ok"},
                "cfu_sim": {"status": cfu_step},
                "gen_agent_cfu": {"status": yosys_step},
                "yosys": {"status": yosys_step},
            },
            "reference": {"stdout_tail": (
                f"CFU_AGENT_PROFILE crc32={ref_cycles}\n"
                f"EMBENCH_VERIFY_PASS benchmark=crc32 verify=1 result={ref_result}\n"
            )},
            "cfu": {"stdout_tail": (
                f"CFU_AGENT_PROFILE crc32={cfu_cycles}\n"
                f"EMBENCH_CFU_STATUS benchmark=crc32 {status} protocol=sticky_csr_801_v1\n"
                f"EMBENCH_VERIFY_PASS benchmark=crc32 verify=1 result={cfu_result}\n"
            )},
        }

    def test_judge_passes_and_enforces_cost_budget(self):
        result = docker_grade.judge(self.task, self.job, self.out, observations=self.observations())
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["gates"]["sim"]["speedup_x100"], 111)
        self.assertTrue(result["gates"]["cost"]["ok"])
        (self.out / "yosys/stat.json").write_text(json.dumps({
            "modules": {"\\AgentCfu": {"num_cells": 101}},
        }))
        result = docker_grade.judge(self.task, self.job, self.out, observations=self.observations())
        self.assertEqual((result["status"], result["stage"], result["reason"]),
                         ("failed", "cost", "yosys_cell_budget"))

    def test_judge_speedup_floor_retains_diagnostic_cost(self):
        result = docker_grade.judge(
            self.task, self.job, self.out,
            observations=self.observations(cfu_cycles=960),
        )
        self.assertEqual((result["status"], result["stage"], result["reason"]),
                         ("failed", "sim", "speedup_floor"))
        self.assertIn("cost", result["gates"])

    def test_judge_rejects_wrong_result_status_and_missing_status(self):
        result = docker_grade.judge(
            self.task, self.job, self.out,
            observations=self.observations(cfu_result=43),
        )
        self.assertEqual((result["status"], result["reason"]), ("failed", "result_mismatch"))
        result = docker_grade.judge(
            self.task, self.job, self.out, observations=self.observations(status="flags=1"),
        )
        self.assertEqual((result["status"], result["reason"]), ("failed", "cfu_execution_error"))
        observations = self.observations()
        observations["cfu"]["stdout_tail"] = (
            "CFU_AGENT_PROFILE crc32=900\n"
            "EMBENCH_VERIFY_PASS benchmark=crc32 verify=1 result=42\n"
        )
        result = docker_grade.judge(self.task, self.job, self.out, observations=observations)
        self.assertEqual((result["status"], result["reason"]), ("failed", "cfu_status_missing"))
        observations = self.observations()
        observations["cfu"]["stdout_tail"] = (
            "CFU_AGENT_PROFILE crc32=900\n"
            "EMBENCH_CFU_STATUS benchmark=crc32 flags=1 protocol=sticky_csr_801_v1\n"
            "EMBENCH_CFU_STATUS benchmark=crc32 flags=0 protocol=sticky_csr_801_v1\n"
            "EMBENCH_VERIFY_PASS benchmark=crc32 verify=1 result=42\n"
        )
        result = docker_grade.judge(self.task, self.job, self.out, observations=observations)
        self.assertEqual((result["status"], result["reason"]), ("failed", "cfu_execution_error"))

    def test_judge_treats_failed_candidate_step_and_reference_as_failure_or_infra(self):
        result = docker_grade.judge(
            self.task, self.job, self.out,
            observations=self.observations(cfu_step="failed"),
        )
        self.assertEqual(result["status"], "failed")
        observations = self.observations()
        observations["steps"]["reference_sim"]["status"] = "failed"
        result = docker_grade.judge(self.task, self.job, self.out, observations=observations)
        self.assertEqual(result["status"], "infra_error")

    def test_judge_distinguishes_reference_step_and_timeout_failures(self):
        for step, status_key, expected in (
            ("reference_sw", "failed", "reference_sw_failed"),
            ("reference_sw", "timeout", "reference_sw_timeout"),
            ("reference_sim", "failed", "reference_sim_failed"),
            ("reference_sim", "timeout", "reference_sim_timeout"),
        ):
            with self.subTest(step=step, status_key=status_key):
                observations = self.observations()
                observations["steps"][step] = {
                    "status": status_key, "returncode": 1,
                    "timed_out": status_key == "timeout", "elapsed_ms": 12,
                }
                result = docker_grade.judge(
                    self.task, self.job, self.out, observations=observations
                )
                gate = result["gates"]["reference"]
                self.assertEqual((result["status"], result["reason"]),
                                 ("infra_error", expected))
                self.assertEqual(gate["failed_step"], step)
                self.assertEqual(gate["reason"], expected)
                self.assertIn("reference_sw", gate["steps"])

    def test_persist_grade_logs_keeps_bounded_failure_evidence(self):
        root = self.base / "run"
        out_dir = self.base / "out"
        base_dir = self.base / "temp"
        (out_dir / "logs").mkdir(parents=True)
        base_dir.mkdir()
        observations = self.observations()
        observations["reference"]["stdout_tail"] += "reference failure line\n"
        (out_dir / "observations.json").write_text(json.dumps(observations))
        (out_dir / "logs/reference_sim.log").write_text("simulation failed\n")
        (base_dir / "worker.stderr").write_text("worker stderr\n")
        report = {}
        docker_grade._persist_grade_logs(
            root, "bench_unit", out_dir, base_dir, observations, report
        )
        dest = root / "grade_logs" / "bench_unit"
        self.assertTrue((dest / "observations.json").is_file())
        self.assertEqual((dest / "logs/reference_sim.log").read_text(),
                         "simulation failed\n")
        self.assertEqual((dest / "worker.stderr").read_text(), "worker stderr\n")
        self.assertIn("reference failure line", report["reference_log_tail"])
        self.assertEqual(report["grade_logs"], str(dest))

    def test_worker_reference_only_needs_no_candidate_directories(self):
        platform = self.base / "platform"
        platform.mkdir()
        (platform / "build.sbt").write_text("// platform\n")
        input_dir = self.base / "input"
        (input_dir / "reference/src").mkdir(parents=True)
        (input_dir / "reference/embench_main.c").write_text("int main(void){return 0;}\n")
        (input_dir / "job.json").write_text(json.dumps({
            "schema": "grade-input/1", "task": "crc32", "hw_lang": "verilog",
            "cost_backend": "yosys", "target_frequency_mhz": 100.0,
            "max_yosys_cells": 100000, "eda_timeout": 60,
            "march": "rv32imc_zicsr_zifencei", "verification": "bench_verify",
            "reference_only": True,
            "gen_flags": ["--mico-agent-cfu"],
            "datapath_flags": [], "reference_cflags": ["-DEMBENCH_NAME=crc32"],
            "cfu_cflags": ["-DEMBENCH_NAME=crc32", "-DUSE_AGENT_CFU"],
            "c_defines": ["-DEMBENCH_NAME=crc32"], "expected_design_files": [],
            "extra_support_c": [], "export_soc_rtl": False,
        }))
        calls = []

        def fake_step(name, argv, *, cwd, timeout, out_dir, scratch_dir, env):
            calls.append(name)
            nt = "CFU_AGENT_PROFILE crc32=1000\nEMBENCH_VERIFY_PASS benchmark=crc32 verify=1 result=42\n"
            return ({"status": "ok", "returncode": 0, "timed_out": False,
                     "elapsed_ms": 1, "log_relpath": f"logs/{name}.log",
                     "log_truncated": False}, nt)

        with mock.patch.object(grade_worker, "_run_step", side_effect=fake_step):
            observations = grade_worker.run_worker(
                input_dir=input_dir, out_dir=self.base / "out",
                platform_dir=platform, scratch_dir=self.base / "scratch",
                home_dir=self.base / "home",
            )
        self.assertEqual(calls, ["reference_sw", "reference_sim"])
        self.assertEqual(observations["reference"]["verify_line"]["verify"], 1)
        self.assertEqual(observations["reference"]["profile_cycles"], 1000)

    def test_judge_rejects_non_object_observations_and_negative_cells(self):
        self.assertEqual(docker_grade.judge(self.task, self.job, self.out, observations=[]),
                         {"status": "infra_error", "reason": "invalid_grade_observations"})
        (self.out / "yosys/stat.json").write_text(json.dumps({
            "modules": {"\\AgentCfu": {"num_cells": -1}},
        }))
        result = docker_grade.judge(self.task, self.job, self.out, observations=self.observations())
        self.assertEqual((result["status"], result["reason"]),
                         ("failed", "yosys_stat_invalid"))

    def test_judge_rejects_symlink_stat_json(self):
        (self.out / "yosys/stat.json").unlink()
        (self.out / "yosys/real.json").write_text(json.dumps({
            "modules": {"\\AgentCfu": {"num_cells": 1}},
        }))
        (self.out / "yosys/stat.json").symlink_to(self.out / "yosys/real.json")
        result = docker_grade.judge(self.task, self.job, self.out, observations=self.observations())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["reason"], "yosys_stat_invalid")

    def test_judge_vivado_stages_frozen_rtl_and_runs_host_runner(self):
        run_root = Path(docker_grade.grading.ROOT) / "agents/generated/runs"
        run_root.mkdir(parents=True, exist_ok=True)
        host_run = Path(tempfile.mkdtemp(prefix="test-grade-vivado-", dir=run_root)).resolve()
        self.addCleanup(shutil.rmtree, host_run, ignore_errors=True)
        frozen = self.out / "frozen_soc"
        frozen.mkdir()
        (frozen / "MiCoSoc.v").write_text("module MiCoSoc(input wire clk); endmodule\n")
        (frozen / "init.bin").write_bytes(b"\x01\x02\x03")
        observations = self.observations()
        observations["frozen_soc"] = {"files": [
            {"path": name, "size": (frozen / name).stat().st_size,
             "sha256": "sha256:" + hashlib.sha256((frozen / name).read_bytes()).hexdigest()}
            for name in ("MiCoSoc.v", "init.bin")
        ]}
        task = embench.Task("crc32", "verilog", "vivado")
        argv_seen = []
        with mock.patch.object(docker_grade.vivado, "load_summary",
                               return_value={"status": "passed", "backend": "vivado"}):
            result = docker_grade.judge(
                task, self.job, self.out, observations=observations,
                host_run_dir=host_run, vivado_runner=lambda argv: argv_seen.append(argv) or 0,
            )
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["gates"]["cost"]["backend"], "vivado")
        self.assertTrue(any("vivado_ppa_report.py" in item for item in argv_seen[0]))
        with mock.patch.object(docker_grade.vivado, "load_summary",
                               return_value={"status": "failed", "backend": "vivado"}):
            result = docker_grade.judge(
                task, self.job, self.out, observations=observations,
                host_run_dir=host_run, vivado_runner=lambda argv: 1,
            )
        self.assertEqual((result["status"], result["reason"]), ("failed", "fpga_ppa"))
        timeout = subprocess.TimeoutExpired("vivado", 1)
        timeout.phase = "vivado_slot_wait"
        with mock.patch.object(docker_grade.resource_slots, "acquire",
                               side_effect=timeout):
            result = docker_grade.judge(
                task, self.job, self.out, observations=observations,
                host_run_dir=host_run,
            )
        self.assertEqual((result["status"], result["reason"]),
                         ("infra_error", "vivado_slot_wait"))

    def test_judge_vivado_with_failed_yosys_precheck_is_serializable(self):
        observations = self.observations(yosys_step="failed")
        task = embench.Task("crc32", "verilog", "vivado")
        with mock.patch.object(docker_grade, "_judge_vivado") as vivado_judge:
            result = docker_grade.judge(
                task, self.job, self.out, observations=observations,
                host_run_dir=self.base / "vivado",
            )
        vivado_judge.assert_not_called()
        self.assertEqual((result["status"], result["reason"]),
                         ("failed", "yosys_failed"))
        json.dumps(result)


class GradeCommandTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()

    def test_worker_command_isolated_and_mounts_only_grade_paths(self):
        argv = docker_grade.worker_command(
            input_dir=self.base / "input", out_dir=self.base / "out",
            scratch_dir=self.base / "scratch", home_dir=self.base / "home",
            image="sha256:image", container_name="grade-test",
        )
        self.assertIn("--network", argv)
        self.assertEqual(argv[argv.index("--network") + 1], "none")
        self.assertIn("--read-only", argv)
        self.assertIn("--cap-drop", argv)
        self.assertIn("--security-opt", argv)
        self.assertIn("type=bind,source=" + str((self.base / "input").resolve())
                      + ",target=/grade/input,readonly", argv)
        self.assertIn("type=bind,source=" + str((self.base / "out").resolve())
                      + ",target=/grade/out", argv)
        self.assertEqual(argv[-3:], ["sha256:image", "/usr/bin/python3",
                                     "/opt/cfubench-grade/grade_worker.py"])

    def test_grade_rejects_image_digest_mismatch_before_worker(self):
        root = self.base / "run"
        root.mkdir()
        task = embench.Task("crc32", "verilog", "yosys")
        (root / "task.json").write_text(json.dumps({
            "platform": {"manifest_digest": "sha256:platform", "image_digest": "sha256:old"},
        }))
        receipt = {"candidate_digest": "sha256:candidate", "task_digest": "sha256:task"}
        with mock.patch.object(docker_grade.runs, "replay", return_value=(task, receipt, {})), \
             mock.patch.object(docker_grade.opencode, "docker_image_digest",
                               return_value="sha256:new"):
            with self.assertRaisesRegex(ValueError, "image digest does not match"):
                docker_grade.grade(root, image="cfubench/solver:test")

    def test_grade_requires_platform_manifest_and_timeout(self):
        root = self.base / "run"
        root.mkdir()
        task = embench.Task("crc32", "verilog", "yosys")
        (root / "task.json").write_text(json.dumps({"platform": {}}))
        receipt = {"candidate_digest": "sha256:candidate", "task_digest": "sha256:task"}
        with mock.patch.object(docker_grade.runs, "replay", return_value=(task, receipt, {})):
            with self.assertRaisesRegex(ValueError, "platform manifest digest"):
                docker_grade.grade(root, image="cfubench/solver:test")
        with self.assertRaisesRegex(ValueError, "timeout"):
            docker_grade.grade(root, image="cfubench/solver:test", grade_timeout=0)

    def test_grade_static_invalid_does_not_start_container(self):
        root = self.base / "run"
        root.mkdir()
        task = embench.Task("crc32", "verilog", "yosys")
        (root / "task.json").write_text(json.dumps({
            "platform": {"manifest_digest": "sha256:platform"},
        }))
        receipt = {"candidate_digest": "sha256:candidate", "task_digest": "sha256:task"}
        with mock.patch.object(docker_grade.runs, "replay", return_value=(task, receipt, {})), \
             mock.patch.object(docker_grade.opencode, "docker_image_digest",
                               return_value="sha256:image"), \
             mock.patch.object(docker_grade.platform_snapshot, "ensure_snapshot",
                               return_value=SimpleNamespace(digest="sha256:platform")), \
             mock.patch.object(docker_grade.grading, "_check_state",
                               side_effect=docker_grade.grading.InvalidSubmission("bad")), \
             mock.patch.object(docker_grade.subprocess, "run") as run:
            report = docker_grade.grade(
                root, image="cfubench/solver:test",
                provenance={"budget_exhausted": True, "forced_grade": True,
                            "grade_trigger": "budget_exhausted"},
            )
        self.assertEqual((report["status"], report["reason"]), ("invalid", "bad"))
        self.assertTrue(report["budget_exhausted"])
        self.assertTrue(report["forced_grade"])
        self.assertEqual(report["grade_trigger"], "budget_exhausted")
        run.assert_not_called()

    def test_grade_rejects_host_platform_snapshot_drift(self):
        root = self.base / "run"
        root.mkdir()
        task = embench.Task("crc32", "verilog", "yosys")
        (root / "task.json").write_text(json.dumps({
            "platform": {"manifest_digest": "sha256:old"},
        }))
        receipt = {"candidate_digest": "sha256:candidate", "task_digest": "sha256:task"}
        with mock.patch.object(docker_grade.runs, "replay", return_value=(task, receipt, {})), \
             mock.patch.object(docker_grade.opencode, "docker_image_digest",
                               return_value="sha256:image"), \
             mock.patch.object(docker_grade.platform_snapshot, "ensure_snapshot",
                               return_value=SimpleNamespace(digest="sha256:new")), \
             mock.patch.object(docker_grade.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "platform snapshot changed"):
                docker_grade.grade(root, image="cfubench/solver:test")
        run.assert_not_called()

    def test_grade_timeout_marks_infra_error_and_cleans_container(self):
        root = self.base / "run"
        root.mkdir()
        task = embench.Task("crc32", "verilog", "yosys")
        (root / "task.json").write_text(json.dumps({
            "platform": {"manifest_digest": "sha256:platform"},
        }))
        receipt = {"candidate_digest": "sha256:candidate", "task_digest": "sha256:task"}
        state = {"run_root": "agents/generated/runs/eval", "benchmark_project": {},
                 "isa_spec": {}}
        with mock.patch.object(docker_grade.runs, "replay", return_value=(task, receipt, {})), \
             mock.patch.object(docker_grade.opencode, "docker_image_digest",
                               return_value="sha256:image"), \
             mock.patch.object(docker_grade.platform_snapshot, "ensure_snapshot",
                               return_value=SimpleNamespace(digest="sha256:platform")), \
             mock.patch.object(docker_grade.grading, "_check_state", return_value=(state, {})), \
             mock.patch.object(docker_grade, "_build_input", return_value={}), \
             mock.patch.object(docker_grade, "worker_command", return_value=["docker"]), \
             mock.patch.object(docker_grade.subprocess, "run",
                               side_effect=subprocess.TimeoutExpired("docker", 1)), \
             mock.patch.object(docker_grade.opencode, "_docker_remove") as remove:
            report = docker_grade.grade(root, image="cfubench/solver:test", grade_timeout=1)
        self.assertEqual((report["status"], report["reason"]), ("infra_error", "grade_timeout"))
        remove.assert_called_once()

    def test_job_payload_carries_private_support_and_expected_design(self):
        task = embench.Task("huffbench", "verilog", "yosys")
        job = docker_grade._build_job(
            task, {"benchmark_project": {"verification": "bench_verify"}, "isa_spec": {}},
            {"design/AgentCfuVerilog.v": "module", "src/libhuffbench.c": "c"},
        )
        self.assertEqual(job["extra_support_c"], ["huffbench_harness.c"])
        self.assertEqual(job["expected_design_files"], ["AgentCfuVerilog.v"])
        self.assertIn("-DEMBENCH_NAME=huffbench", job["c_defines"])
        self.assertEqual(job["gen_flags"][-1], "--mico-agent-cfu")


if __name__ == "__main__":
    unittest.main()
