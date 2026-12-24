"""Offline tests for the P2 image/build helpers and Docker sandbox arguments."""

import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from cfubench import __main__ as cli, image_build, opencode, platform_snapshot, runs


class PlatformImageTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.binary = self.base / "opencode"
        self.binary.write_text("#!/bin/sh\n")
        self.binary.chmod(0o700)
        self.work = self.base / "run/work"
        self.work.mkdir(parents=True)

    def test_docker_sandbox_is_read_only_and_mounts_only_declared_paths(self):
        config = self.base / "config.json"
        config.write_text("{}\n")
        argv = opencode.docker_sandbox(
            self.base / "run", str(self.binary), image="cfubench/solver:test",
            container_name="cfubench-test", config=config, network=True,
        )
        self.assertEqual(argv[:4], [shutil.which("docker"), "run", "--rm", "--name"])
        self.assertIn("--read-only", argv)
        self.assertIn("--cap-drop", argv)
        network = argv.index("--network")
        self.assertEqual(argv[network + 1], "host")
        self.assertIn("type=bind,source=" + str(self.work) + ",target=/work", argv)
        self.assertIn("type=bind,source=" + str(self.base / "run/scratch") + ",target=/scratch", argv)
        self.assertIn("type=bind,source=" + str(self.base / "run/home") + ",target=/home/agent", argv)
        self.assertIn("type=bind,source=" + str(self.binary) + ",target=/opt/opencode,readonly", argv)
        self.assertIn(
            "type=bind,source=" + str(config) + ",target=/config/opencode.json,readonly", argv
        )
        self.assertEqual(argv[-2:], ["cfubench/solver:test", "/opt/opencode"])
        self.assertTrue((self.base / "run/scratch").is_dir())
        self.assertTrue((self.base / "run/home").is_dir())

    def test_docker_sandbox_defaults_to_no_network(self):
        argv = opencode.docker_sandbox(
            self.base / "run", str(self.binary), image="img", container_name="c",
        )
        network = argv.index("--network")
        self.assertEqual(argv[network + 1], "none")

    def test_bwrap_sandbox_mounts_persistent_home_for_plan_first(self):
        home = self.base / "home"
        home.mkdir()
        with mock.patch.object(opencode.shutil, "which", side_effect=lambda name: (
                str(self.binary) if name == self.binary.name else "/usr/bin/bwrap")):
            argv = opencode.sandbox(self.work, str(self.binary), home=home)
        bind = argv.index("--bind")
        self.assertEqual(argv[bind + 1:bind + 3], [str(home.resolve()), "/home/agent"])

    def test_docker_sandbox_can_mount_work_read_only_for_plan(self):
        argv = opencode.docker_sandbox(
            self.base / "run", str(self.binary), image="img", container_name="c",
            read_only_work=True,
        )
        self.assertIn(
            "type=bind,source=" + str(self.base / "run/work") + ",target=/work,readonly",
            argv,
        )

    def test_sandboxes_pass_the_task_cost_backend(self):
        (self.base / "run/task.json").write_text(
            json.dumps({"task": {"cost_backend": "yosys"}}), encoding="utf-8"
        )
        docker_argv = opencode.docker_sandbox(
            self.base / "run", str(self.binary), image="img", container_name="c",
        )
        self.assertIn("CFUBENCH_COST_BACKEND=yosys", docker_argv)
        with mock.patch.object(opencode.shutil, "which", side_effect=lambda name: (
                str(self.binary) if name == self.binary.name else "/usr/bin/bwrap")):
            bwrap_argv = opencode.sandbox(self.work, str(self.binary))
        self.assertIn("CFUBENCH_COST_BACKEND", bwrap_argv)
        self.assertEqual(
            bwrap_argv[bwrap_argv.index("CFUBENCH_COST_BACKEND") + 1], "yosys"
        )

    def test_run_image_records_digest_and_uses_scratch_selftest_contract(self):
        platform = self.base / "platform"
        platform.mkdir()
        snapshot = SimpleNamespace(root=platform, digest="sha256:fixture")
        seen = {}

        def fake_solve(root, instruction, **kwargs):
            seen["image"] = kwargs.get("image")
            seen["instruction"] = instruction
            for name in ("design/AgentCfuVerilog.v", "src/crc_32.c"):
                path = root / "work" / name
                path.write_text(path.read_text() + "// edit\n")
            (root / "agent.json").write_text(json.dumps({"status": "completed"}))

        args = cli.parser().parse_args([
            "run", "--task", "crc32", "--run-id", "image-wired", "--hw-lang", "verilog",
            "--model", "local/fake", "--opencode-bin", str(self.binary),
            "--image", "cfubench/solver:test",
        ])
        with mock.patch.object(runs, "RUNS", self.base / "runs"), \
             mock.patch.object(platform_snapshot, "ensure_snapshot", return_value=snapshot), \
             mock.patch.object(opencode, "docker_image_digest", return_value="sha256:image-id"), \
             mock.patch.object(opencode, "solve", side_effect=fake_solve):
            result = cli.dispatch(args)
        self.assertEqual(result["status"], "sealed")
        self.assertEqual(seen["image"], "sha256:image-id")
        self.assertIn("Use /scratch for scratch files", seen["instruction"])
        self.assertIn(
            "selftest --task crc32 --hw-lang verilog --frequency-mhz 100",
            seen["instruction"],
        )
        root = self.base / "runs" / "image-wired"
        self.assertEqual(
            json.loads((root / "task.json").read_text())["platform"],
            {"manifest_digest": "sha256:fixture", "image_digest": "sha256:image-id"},
        )
        self.assertEqual(
            json.loads((root / "recipe.json").read_text())["platform"],
            {"manifest_digest": "sha256:fixture", "image_digest": "sha256:image-id"},
        )

    def test_prepare_records_platform_digest(self):
        platform = self.base / "platform"
        platform.mkdir()
        snapshot = SimpleNamespace(root=platform, digest="sha256:fixture")
        args = cli.parser().parse_args([
            "prepare", "--task", "crc32", "--run-id", "prepared", "--hw-lang", "verilog",
        ])
        with mock.patch.object(runs, "RUNS", self.base / "runs"), \
             mock.patch.object(platform_snapshot, "ensure_snapshot", return_value=snapshot):
            result = cli.dispatch(args)
        root = self.base / "runs" / "prepared"
        self.assertEqual(result["run_id"], "prepared")
        self.assertEqual(
            json.loads((root / "task.json").read_text())["platform"],
            {"manifest_digest": "sha256:fixture"},
        )

    def test_image_build_stages_allowlisted_platform_and_client(self):
        snapshot_root = self.base / "platform"
        (snapshot_root / "cpu").mkdir(parents=True)
        (snapshot_root / "cpu/MiCoSoc.scala").write_text("// SoC\n")
        snapshot = SimpleNamespace(root=snapshot_root, digest="sha256:fixture")
        seen = {}

        def fake_run(argv, check=False, **kwargs):
            context = Path(argv[-1])
            seen["platform"] = (context / "platform/repo/cpu/MiCoSoc.scala").read_text()
            seen["client"] = sorted(p.name for p in (context / "client").iterdir())
            seen["dockerfile"] = (context / "Dockerfile").is_file()
            seen["argv"] = argv
            iidfile = Path(argv[argv.index("--iidfile") + 1])
            iidfile.write_text("sha256:image-id\n")
            return SimpleNamespace(returncode=0)

        def fake_output(argv, **kwargs):
            assert argv[-1] == "sha256:image-id"
            return json.dumps({
                "Id": "sha256:image-id",
                "Config": {"Labels": {"cfubench.platform.manifest_digest": "sha256:fixture"}},
            })

        with mock.patch.object(image_build.shutil, "which", return_value="/usr/bin/docker"), \
             mock.patch.object(image_build.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(image_build.subprocess, "check_output", side_effect=fake_output):
            result = image_build.build_image("cfubench/solver:test", snapshot=snapshot)
        self.assertEqual(seen["platform"], "// SoC\n")
        self.assertEqual(seen["client"], ["bench", "entrypoint", "llm-relay", "selftest"])
        self.assertTrue(seen["dockerfile"])
        self.assertIn("--iidfile", seen["argv"])
        self.assertIn("PLATFORM_MANIFEST_DIGEST=sha256:fixture", seen["argv"])
        self.assertEqual(result["image_id"], "sha256:image-id")

    def test_image_build_rejects_empty_iidfile(self):
        snapshot_root = self.base / "platform"
        (snapshot_root / "cpu").mkdir(parents=True)
        (snapshot_root / "cpu/MiCoSoc.scala").write_text("// SoC\n")
        snapshot = SimpleNamespace(root=snapshot_root, digest="sha256:fixture")
        with mock.patch.object(image_build.shutil, "which", return_value="/usr/bin/docker"), \
             mock.patch.object(image_build.subprocess, "run",
                               return_value=SimpleNamespace(returncode=0)), \
             mock.patch.object(image_build.subprocess, "check_output") as check:
            with self.assertRaisesRegex(ValueError, "did not produce an image ID"):
                image_build.build_image("cfubench/solver:test", snapshot=snapshot)
        check.assert_not_called()

    def test_docker_image_digest_uses_one_inspect_and_keeps_docker_env(self):
        image = {
            "Id": "sha256:image-id",
            "Config": {"Labels": {"cfubench.platform.manifest_digest": "sha256:fixture"}},
        }
        env = {"DOCKER_HOST": "unix:///tmp/docker.sock", "DOCKER_CONFIG": "/tmp/docker-config",
               "FAKE_SECRET": "must-not-leak"}
        with mock.patch.object(opencode.shutil, "which", return_value="/usr/bin/docker"), \
             mock.patch.object(opencode.subprocess, "check_output",
                               return_value=json.dumps(image)) as check, \
             mock.patch.dict(os.environ, env, clear=True):
            result = opencode.docker_image_digest("cfubench/solver:test",
                                                  platform_digest="sha256:fixture")
        self.assertEqual(result, "sha256:image-id")
        self.assertEqual(check.call_count, 1)
        passed_env = check.call_args.kwargs["env"]
        self.assertEqual(passed_env["DOCKER_HOST"], env["DOCKER_HOST"])
        self.assertEqual(passed_env["DOCKER_CONFIG"], env["DOCKER_CONFIG"])
        self.assertNotIn("FAKE_SECRET", passed_env)

    def test_docker_image_digest_reports_daemon_permission_denied(self):
        error = subprocess.CalledProcessError(
            1, ['docker', 'image', 'inspect'],
            stderr='permission denied while trying to connect to the Docker daemon socket',
        )
        with mock.patch.object(opencode.shutil, 'which', return_value='/usr/bin/docker'), \
             mock.patch.object(opencode.subprocess, 'check_output', side_effect=error):
            with self.assertRaisesRegex(ValueError, 'Docker daemon.*permission denied'):
                opencode.docker_image_digest('cfubench/solver:test')

    def test_docker_solve_cleans_container_in_finally_after_abnormal_exit(self):
        root = self.base / "run"
        (root / "work").mkdir(parents=True, exist_ok=True)
        calls = []

        def fake_run(argv, **kwargs):
            calls.append((argv, kwargs))
            if len(calls) == 1:
                raise KeyboardInterrupt()
            return SimpleNamespace(returncode=0)

        with mock.patch.object(opencode, "docker_sandbox", return_value=["docker-run"]), \
             mock.patch.object(opencode.shutil, "which", return_value="/usr/bin/docker"), \
             mock.patch.object(opencode.subprocess, "run", side_effect=fake_run), \
             mock.patch.dict(os.environ,
                             {"DOCKER_HOST": "unix:///tmp/docker.sock", "FAKE_SECRET": "hidden"},
                             clear=True):
            with self.assertRaises(KeyboardInterrupt):
                opencode.solve(root, "prompt", binary="opencode", model="local/fake",
                               timeout=1, network=False, config=None, image="cfubench/solver:test")
        self.assertEqual(calls[0][1]["env"]["DOCKER_HOST"], "unix:///tmp/docker.sock")
        self.assertNotIn("FAKE_SECRET", calls[0][1]["env"])
        self.assertEqual(calls[1][0][:3], ["/usr/bin/docker", "rm", "-f"])
        self.assertEqual(calls[1][1]["env"]["DOCKER_HOST"], "unix:///tmp/docker.sock")

    def test_docker_remove_is_best_effort(self):
        with mock.patch.object(opencode.shutil, "which", return_value="/usr/bin/docker"), \
             mock.patch.object(opencode.subprocess, "run", side_effect=OSError("daemon gone")):
            opencode._docker_remove("cfubench-test")

    def test_public_self_test_stub_replaces_only_masked_body(self):
        path = Path(__file__).resolve().parents[2] / "cfubench" / "client" / "selftest"
        loader = importlib.machinery.SourceFileLoader("cfubench_selftest_test", str(path))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        text = "int verify_benchmark(int r) { /* verify_benchmark body hidden from agent */ }\n"
        replaced, changed = module._public_source(text)
        self.assertTrue(changed)
        self.assertIn("return 1;", replaced)
        self.assertNotIn("hidden from agent", replaced)
        self.assertIn("int verify_benchmark", replaced)
        self.assertEqual(module._public_source("int verify_benchmark(int r) { return r; }\n"),
                         ("int verify_benchmark(int r) { return r; }\n", False))
        unrelated = "void helper(void) { /* verify_benchmark body hidden from agent */ }\n"
        self.assertEqual(module._public_source(unrelated), (unrelated, False))
        source = self.base / "support-source"
        target = self.base / "support-target"
        source.mkdir()
        target.mkdir()
        (source / "beebsc.h").write_text("new header\n")
        (target / "beebsc.h").write_text("old header\n")
        (target / "beebsc.h").chmod(0o444)
        module._copy_tree_sources(source, target)
        self.assertEqual((target / "beebsc.h").read_text(), "new header\n")

    def test_selftest_restores_modified_platform_sources_and_preserves_cache(self):
        path = Path(__file__).resolve().parents[2] / "cfubench" / "client" / "selftest"
        loader = importlib.machinery.SourceFileLoader("cfubench_selftest_restore_test", str(path))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        platform = self.base / "platform-src"
        repo = self.base / "staged-repo"
        (platform / "src").mkdir(parents=True)
        (platform / "build.sbt").write_text("build\n")
        (platform / "src" / "MiCoSocSim.scala").write_text("probe.checkLiveness = true\n")
        (platform / ".jvmopts").write_text("opts\n")
        module.PLATFORM = platform
        module.REPO = repo
        module._copy_platform()
        (repo / "src" / "MiCoSocSim.scala").write_text("probe.checkLiveness = false\n")
        (repo / "src" / "Injected.scala").write_text("injected\n")
        (repo / "target").mkdir()
        (repo / "target" / "cache.class").write_bytes(b"cache")
        (repo / "project" / "target").mkdir(parents=True)
        (repo / "project" / "target" / "cache").write_bytes(b"cache")
        (repo / "ext" / "SpinalHDL" / "core" / "target").mkdir(parents=True)
        (repo / "ext" / "SpinalHDL" / "core" / "target" / "cache").write_bytes(b"cache")
        module._copy_platform()
        self.assertEqual((repo / "src" / "MiCoSocSim.scala").read_text(),
                         "probe.checkLiveness = true\n")
        self.assertFalse((repo / "src" / "Injected.scala").exists())
        self.assertTrue((repo / "target" / "cache.class").exists())
        self.assertTrue((repo / "project" / "target" / "cache").exists())
        self.assertTrue((repo / "ext" / "SpinalHDL" / "core" / "target" / "cache").exists())
        self.assertTrue((repo / ".jvmopts").exists())

    def test_selftest_timeout_kills_spawned_process_group(self):
        path = Path(__file__).resolve().parents[2] / "cfubench" / "client" / "selftest"
        loader = importlib.machinery.SourceFileLoader("cfubench_selftest_timeout_test", str(path))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        module.LOGS = self.base / "selftest-logs"
        marker = self.base / "child-survived"
        child = (
            "import time; time.sleep(0.7); "
            f"open({str(marker)!r}, 'w').write('alive')"
        )
        parent = (
            "import subprocess, sys, time; "
            f"subprocess.Popen([sys.executable, '-c', {child!r}]); "
            "time.sleep(60)"
        )
        code, log_path = module._run(
            "sim", [sys.executable, "-c", parent], timeout=0.3, cwd=self.base
        )
        self.assertIsNone(code)
        self.assertIn("[timeout after 0.3s]", log_path.read_text())
        time.sleep(0.9)
        self.assertFalse(marker.exists())

    def test_selftest_run_nonzero_exit_returns_code_and_tail(self):
        path = Path(__file__).resolve().parents[2] / "cfubench" / "client" / "selftest"
        loader = importlib.machinery.SourceFileLoader("cfubench_selftest_failure_test", str(path))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        module.LOGS = self.base / "selftest-logs"
        code, log_path = module._run(
            "soc",
            [sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"],
            timeout=5,
            cwd=self.base,
        )
        self.assertEqual(code, 3)
        self.assertIn("boom", log_path.read_text())


if __name__ == "__main__":
    unittest.main()
