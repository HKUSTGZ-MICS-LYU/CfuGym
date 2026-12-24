"""Offline tests for the layered selftest interface and constraints."""

import importlib.machinery
import importlib.util
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock


def load_selftest():
    path = Path(__file__).resolve().parents[2] / "cfubench" / "client" / "selftest"
    loader = importlib.machinery.SourceFileLoader("cfubench_selftest_modes_test", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class SelftestModesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="cfu-st-")
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.mod = load_selftest()
        self.platform = self.base / "platform"
        self.platform.mkdir()
        self.work = self.base / "work"
        (self.work / "design").mkdir(parents=True)
        self.mod.PLATFORM = self.platform
        self.mod.WORK = self.work
        self.mod.SCRATCH = self.base
        self.mod.REPO = self.base
        self.mod.LOGS = self.base / "logs"
        self.mod.SIM_ROOT = self.base / "sim_cache"
        self.mod.SW_STATE = self.base / "sw_state"
        self.mod.LOCK_PATH = self.base / ".selftest.lock"
        self.lock = mock.Mock()

    def _patch_common(self, cfg, labels, sim_result):
        cfg.mkdir(parents=True, exist_ok=True)
        (cfg / "embench_main.elf").write_bytes(b"elf")
        self.mod._seed_caches = mock.Mock()
        self.mod._acquire_lock = mock.Mock(return_value=self.lock)
        self.mod._stage = mock.Mock(return_value=cfg)

        def fake_run(label, argv, timeout, cwd=None):
            labels.append((label, argv))
            if label == "unit-build":
                (cfg / "unit_main.elf").write_bytes(b"unit-elf")
            return 0, self.mod.LOGS / f"{label}.log"

        self.mod._run = mock.Mock(side_effect=fake_run)
        self.mod._run_sim = mock.Mock(side_effect=sim_result)

    def test_unit_mode_requires_dev_test_path_and_parses_contract(self):
        dev = self.base / "dev_tests"
        dev.mkdir()
        test = dev / "unit.c"
        test.write_text("int cfu_unit_test(void){return 0;}\n")
        cfg = self.base / "stage" / "cfu"
        labels = []

        def fake_sim(language, flags, timeout, deadline=None):
            log = self.base / "unit-sim.log"
            log.write_text("UNIT_SELFTEST rc=0 cfu_flags=0\n")
            return 0, log

        self._patch_common(cfg, labels, fake_sim)
        with mock.patch.object(self.mod, "_log") as log:
            code = self.mod.main([
                "--task", "crc32", "--hw-lang", "verilog", "--mode", "unit",
                "--test", str(test),
            ])
        self.assertEqual(code, 0)
        self.assertEqual((cfg / "unit_test.c").read_text(), test.read_text())
        self.assertIn("cfu_unit_test", (cfg / "unit_main.c").read_text())
        self.assertEqual(labels[0][0], "unit-build")
        self.assertTrue(any("status=passed" in call.args[0] for call in log.call_args_list))

    def test_unit_mode_fails_on_cfu_flags_or_bad_path(self):
        dev = self.base / "dev_tests"
        dev.mkdir()
        test = dev / "unit.c"
        test.write_text("int cfu_unit_test(void){return 0;}\n")
        cfg = self.base / "stage" / "cfu"
        labels = []

        def fake_sim(language, flags, timeout, deadline=None):
            log = self.base / "unit-sim.log"
            log.write_text("UNIT_SELFTEST rc=0 cfu_flags=9\n")
            return 0, log

        self._patch_common(cfg, labels, fake_sim)
        with mock.patch.object(self.mod, "_log") as log:
            code = self.mod.main([
                "--task", "crc32", "--hw-lang", "verilog", "--mode", "unit",
                "--test", str(test),
            ])
        self.assertEqual(code, 1)
        self.assertTrue(any("status=failed" in call.args[0] for call in log.call_args_list))

        outside = self.base / "outside.c"
        outside.write_text("int cfu_unit_test(void){return 0;}\n")
        with mock.patch.object(self.mod, "_log"):
            code = self.mod.main([
                "--task", "crc32", "--hw-lang", "verilog", "--mode", "unit",
                "--test", str(outside),
            ])
        self.assertEqual(code, 2)

    def test_full_mode_skips_soc_gen_unless_requested(self):
        cfg = self.base / "stage" / "cfu"
        labels = []

        def fake_sim(language, flags, timeout, deadline=None):
            log = self.base / "full-sim.log"
            log.write_text("PUBLIC_SELFTEST benchmark=crc32 result=1 verify=1\n")
            return 0, log

        self._patch_common(cfg, labels, fake_sim)
        code = self.mod.main(["--task", "crc32", "--hw-lang", "verilog"])
        self.assertEqual(code, 0)
        self.assertNotIn("soc", [label for label, _argv in labels])
        self.assertIn("software", [label for label, _argv in labels])

        labels.clear()
        with mock.patch.object(self.mod, "_log"):
            code = self.mod.main([
                "--task", "crc32", "--hw-lang", "verilog", "--mode", "full",
                "--check-soc-gen",
            ])
        self.assertEqual(code, 0)
        self.assertIn("soc", [label for label, _argv in labels])

    def test_unit_test_path_rejects_symlink_and_escaping_path(self):
        dev = self.base / "dev_tests"
        dev.mkdir()
        target = dev / "real.c"
        target.write_text("int cfu_unit_test(void){return 0;}\n")
        link = dev / "link.c"
        link.symlink_to(target)
        with self.assertRaises(ValueError):
            self.mod._resolve_unit_test(str(link))
        with self.assertRaises(ValueError):
            self.mod._resolve_unit_test(str(dev / ".." / "outside.c"))
        self.assertEqual(self.mod._resolve_unit_test(str(target)), target.resolve())

    def test_classpath_cache_invalidates_when_hardware_reverts(self):
        design = self.work / "design"
        (design / "AgentCfu.scala").write_text("version A\n")
        (design / "AgentCfuFiber.scala").write_text("fiber\n")
        self.mod.SIM_ROOT.mkdir(parents=True)
        lib_a = self.base / "a"; lib_a.mkdir()
        lib_b = self.base / "b"; lib_b.mkdir()
        self.mod._sbt_prefix = lambda language: ["sbt"]
        calls = []
        log = self.base / "classpath.log"

        def fake_run(label, argv, timeout, cwd=None):
            calls.append((label, argv))
            log.write_text(f"{lib_a}{os.pathsep}{lib_b}\n")
            return 0, log

        self.mod._run = mock.Mock(side_effect=fake_run)
        cp1 = self.mod._sim_classpath("spinal", 10)
        self.assertEqual(cp1, f"{lib_a}{os.pathsep}{lib_b}")
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.mod._sim_classpath("spinal", 10), cp1)
        self.assertEqual(len(calls), 1)
        (design / "AgentCfu.scala").write_text("version B\n")
        self.assertEqual(self.mod._sim_classpath("spinal", 10), cp1)
        self.assertEqual(len(calls), 2)
        # Reverting to A must re-export rather than reusing the active B bytecode.
        (design / "AgentCfu.scala").write_text("version A\n")
        self.assertEqual(self.mod._sim_classpath("spinal", 10), cp1)
        self.assertEqual(len(calls), 3)

    def test_budgeted_timeout_accepts_missing_deadline(self):
        self.assertEqual(self.mod._budgeted_timeout(None, 12), 12.0)

    def test_timing_mode_reports_structural_estimate(self):
        labels = []
        self.mod._seed_caches = mock.Mock()
        self.mod._acquire_lock = mock.Mock(return_value=self.lock)
        self.mod._stage = mock.Mock(return_value=self.base / "stage/embench_crc32/cfu")

        def fake_run(label, argv, timeout, cwd=None):
            labels.append(label)
            if label == "hw":
                rtl = self.base / "hw_out/rtl"
                rtl.mkdir(parents=True, exist_ok=True)
                (rtl / "AgentCfu.v").write_text("module AgentCfu; endmodule\n")
            elif label == "timing-generic":
                out = self.base / "hw_out/timing"
                out.mkdir(parents=True, exist_ok=True)
                (out / "stat_generic.json").write_text(
                    '{"modules":{"\\\\AgentCfu":{"num_cells":42}}}\n'
                )
                (out / "ltp.txt").write_text(
                    "Longest topological path in AgentCfu (length=17):\n"
                )
            elif label == "timing-xilinx":
                out = self.base / "hw_out/timing"
                (out / "stat_xilinx.json").write_text(
                    '{"modules":{"\\\\AgentCfu":{"num_cells":128,"num_cells_by_type":'
                    '{"LUT6":40,"FDCE":30,"MUXF7":2,"CARRY8":4,"DSP48E2":1}}}}\n'
                )
            return 0, self.mod.LOGS / f"{label}.log"

        self.mod._run = mock.Mock(side_effect=fake_run)
        with mock.patch.object(self.mod, "_log"):
            code = self.mod.main([
                "--task", "crc32", "--hw-lang", "spinal", "--mode", "timing",
            ])
        self.assertEqual(code, 0)
        self.assertEqual(labels, ["hw", "timing-generic", "timing-xilinx"])
        result = json.loads((self.base / "hw_out/timing/timing.json").read_text())
        self.assertTrue(result["estimate_only"])
        self.assertEqual(result["lut"], 40)
        self.assertEqual(result["ff"], 30)
        self.assertEqual(result["dsp"], 1)
        self.assertEqual(result["logic_depth"], 17)

    def test_timing_mode_is_rejected_for_yosys_tasks(self):
        with mock.patch.dict(os.environ, {"CFUBENCH_COST_BACKEND": "yosys"}):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.mod.main([
                    "--task", "crc32", "--hw-lang", "spinal", "--mode", "timing",
                ])


if __name__ == "__main__":
    unittest.main()
