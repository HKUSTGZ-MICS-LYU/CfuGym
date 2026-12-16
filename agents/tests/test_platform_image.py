"""Offline tests for the P2 image/build helpers and Docker sandbox arguments."""

import importlib.machinery
import importlib.util
import json
from pathlib import Path
import shutil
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
        self.assertEqual(seen["image"], "cfubench/solver:test")
        self.assertIn("Use /scratch for scratch files", seen["instruction"])
        self.assertIn("selftest --task crc32 --hw-lang verilog", seen["instruction"])
        root = self.base / "runs" / "image-wired"
        self.assertEqual(
            json.loads((root / "task.json").read_text())["platform"],
            {"manifest_digest": "sha256:fixture", "image_digest": "sha256:image-id"},
        )
        self.assertEqual(
            json.loads((root / "recipe.json").read_text())["platform"],
            {"manifest_digest": "sha256:fixture", "image_digest": "sha256:image-id"},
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
            return SimpleNamespace(returncode=0)

        def fake_output(argv, **kwargs):
            return "sha256:image-id\n" if "{{.Id}}" in argv else "sha256:fixture\n"

        with mock.patch.object(image_build.shutil, "which", return_value="/usr/bin/docker"), \
             mock.patch.object(image_build.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(image_build.subprocess, "check_output", side_effect=fake_output):
            result = image_build.build_image("cfubench/solver:test", snapshot=snapshot)
        self.assertEqual(seen["platform"], "// SoC\n")
        self.assertEqual(seen["client"], ["bench", "entrypoint", "selftest"])
        self.assertTrue(seen["dockerfile"])
        self.assertIn("PLATFORM_MANIFEST_DIGEST=sha256:fixture", seen["argv"])
        self.assertEqual(result["image_id"], "sha256:image-id")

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


if __name__ == "__main__":
    unittest.main()
