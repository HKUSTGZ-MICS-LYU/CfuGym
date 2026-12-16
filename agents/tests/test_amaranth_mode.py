"""Focused unit tests for `--hw-lang amaranth` (CFU-Playground-style Amaranth 0.5 mode)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

from agents.cfu_design_agent import cli, prompts
from agents.cfu_design_agent.runtime import commands, dependencies, policy, stage_services, tools
from agents.cfu_design_agent.stages import fallbacks


REPO_ROOT = Path(__file__).resolve().parents[2]
EMITTER_PATH = REPO_ROOT / "src" / "main" / "python" / "amaranth_cfu" / "emit_agent_cfu_amaranth.py"


def _load_emitter_module():
    spec = importlib.util.spec_from_file_location("emit_agent_cfu_amaranth", EMITTER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class AmaranthModeTests(unittest.TestCase):
    def test_cli_accepts_amaranth_hw_lang(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(["--embench", "crc32", "--hw-lang", "amaranth", "--dry-run"])
        self.assertEqual(args.hw_lang, "amaranth")

    def test_overlay_paths_and_cross_language_rejection(self) -> None:
        run_root = "agents/generated/runs/unit-amaranth-paths"
        self.assertEqual(
            tools.design_source_files("amaranth"),
            ("src/main/python/amaranth_cfu/AgentCfuAmaranth.py",),
        )
        self.assertIn(
            "src/main/python/amaranth_cfu/AgentCfuAmaranthLib.py",
            tools.default_context_files("amaranth"),
        )
        self.assertEqual(
            tools.design_workspace_paths(run_root, hw_lang="amaranth"),
            {
                "src/main/python/amaranth_cfu/AgentCfuAmaranth.py":
                    f"{run_root}/workspace/design/AgentCfuAmaranth.py",
            },
        )
        self.assertEqual(
            tools.redirect_target(
                "src/main/python/amaranth_cfu/AgentCfuAmaranth.py",
                run_root,
                hw_lang="amaranth",
            ),
            f"{run_root}/workspace/design/AgentCfuAmaranth.py",
        )
        self.assertEqual(
            tools.redirect_target(
                "src/main/scala/vexiiriscv/soc/mico/AgentCfuVerilog.v",
                run_root,
                hw_lang="amaranth",
            ),
            "",
        )

        acc_policy = policy.load_policy(REPO_ROOT)
        tb_amaranth = tools.RepoToolbox(
            REPO_ROOT, dry_run=True, policy=acc_policy, stage="implementation",
            run_root=run_root, hw_lang="amaranth",
        )
        self.assertEqual(
            tb_amaranth.resolve_target("src/main/python/amaranth_cfu/AgentCfuAmaranth.py"),
            f"{run_root}/workspace/design/AgentCfuAmaranth.py",
        )
        for forbidden in (
            f"{run_root}/workspace/design/AgentCfu.scala",
            f"{run_root}/workspace/design/AgentCfuFiber.scala",
            f"{run_root}/workspace/design/AgentCfuVerilog.v",
            "src/main/python/amaranth_cfu/AgentCfuAmaranthLib.py",
        ):
            with self.assertRaises(ValueError):
                tb_amaranth.resolve_target(forbidden)

        tb_verilog = tools.RepoToolbox(
            REPO_ROOT, dry_run=True, policy=acc_policy, stage="implementation",
            run_root=run_root, hw_lang="verilog",
        )
        with self.assertRaises(ValueError):
            tb_verilog.resolve_target(f"{run_root}/workspace/design/AgentCfuAmaranth.py")

    def test_policy_and_commands_for_amaranth_mode(self) -> None:
        run_root = "agents/generated/runs/unit-amaranth-cmds"
        isa_spec = {
            "datapath": {"vlen": 512, "xlen": 32, "regDepth": 4, "scalarRegDepth": 8},
            "memory": {"load": True, "store": False},
        }
        state = {
            "workdir": str(REPO_ROOT),
            "run_root": run_root,
            "hw_lang": "amaranth",
            "workload_spec": {"source_kind": "embench", "benchmark_name": "crc32"},
            "isa_spec": isa_spec,
        }
        emit_cmd = commands.agent_cfu_amaranth_emit_command(state, isa_spec)
        self.assertEqual(emit_cmd[:2], ["python3", "src/main/python/amaranth_cfu/emit_agent_cfu_amaranth.py"])
        self.assertIn(f"{run_root}/workspace/design/AgentCfuAmaranth.py", emit_cmd)
        self.assertIn(f"{run_root}/workspace/design/AgentCfuVerilog.v", emit_cmd)
        self.assertIn("--vlen", emit_cmd)
        self.assertIn("512", emit_cmd)
        self.assertIn("--no-store", emit_cmd)

        acc_policy = policy.load_policy(REPO_ROOT)
        for stage in ("implementation", "conformance", "validation", "cost"):
            acc_policy.check_command(stage, "amaranth_emit", emit_cmd, REPO_ROOT)

        self.assertEqual(commands.agent_cfu_overlay_settings(state), [])
        gen_cmds = commands.agent_cfu_overlay_commands(state, isa_spec)
        self.assertEqual(len(gen_cmds), 1)
        self.assertIn(f"--agent-cfu-verilog {run_root}/workspace/design/AgentCfuVerilog.v", " ".join(gen_cmds[0]))
        sim_cmds = commands.agent_cfu_sim_commands(state, isa_spec, elf="sw/test.elf")
        self.assertIn(f"--agent-cfu-verilog {run_root}/workspace/design/AgentCfuVerilog.v", " ".join(sim_cmds[0]))
        base_sim_cmds = commands.agent_cfu_sim_commands(state, isa_spec, elf="sw/test.elf", baseline=True)
        self.assertNotIn("--agent-cfu-verilog", " ".join(base_sim_cmds[0]))

    def test_prompts_fallbacks_and_integrity_for_amaranth(self) -> None:
        self.assertIs(prompts.system_prompt({"hw_lang": "amaranth"}), prompts.AMARANTH_SYSTEM_PROMPT)
        self.assertIn("AgentCfuAmaranth.py", prompts.hw_lang_design_guidance("amaranth"))
        hw_prompt = prompts.hardware_prompt(
            "Accelerate crc32",
            {"name": "crc32"},
            "analysis",
            "contract",
            {"files": {"src/main/python/amaranth_cfu/AgentCfuAmaranth.py": "def make_cfu(params=None): pass"}},
            agent_tools=False,
            state={"hw_lang": "amaranth"},
        )
        self.assertIn("Amaranth 0.5", hw_prompt)
        self.assertIn("```python", hw_prompt)
        self.assertIn("AgentCfuAmaranth.py", fallbacks.deterministic_hardware_plan("t", "c", hw_lang="amaranth"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_root = "agents/generated/runs/unit-amaranth-integrity"
            target = root / run_root / "workspace" / "design" / "AgentCfuAmaranth.py"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("def make_cfu(params=None):\n    pass\n", encoding="utf-8")
            state = {"workdir": str(root), "run_root": run_root, "hw_lang": "amaranth", "isa_spec": {}}
            tb = tools.RepoToolbox(root, policy=policy.load_policy(REPO_ROOT), stage="implementation",
                                   run_root=run_root, hw_lang="amaranth")
            evidence: dict = {}
            problems = stage_services.hardware_integrity_problems(state, tb, evidence=evidence)
            self.assertEqual(problems, [])
            self.assertEqual(evidence["hw_lang"], "amaranth")
            self.assertFalse(evidence["checked"])

    def test_fingerprints_isolate_amaranth_mode(self) -> None:
        base = {"workdir": str(REPO_ROOT), "run_root": "", "isa_spec": {}, "workload_spec": {}}
        fp_spinal = dependencies.input_fingerprints({**base, "hw_lang": "spinal"})
        fp_verilog = dependencies.input_fingerprints({**base, "hw_lang": "verilog"})
        fp_amaranth = dependencies.input_fingerprints({**base, "hw_lang": "amaranth"})
        self.assertNotEqual(fp_amaranth["hw_build"], fp_spinal["hw_build"])
        self.assertNotEqual(fp_amaranth["hw_build"], fp_verilog["hw_build"])

    def test_emitter_ast_guard_and_cfu_playground_style_emit(self) -> None:
        emitter = _load_emitter_module()
        with self.assertRaises(ValueError):
            emitter.validate_amaranth_ast("import os\nos.system('id')\n", "bad.py")
        with self.assertRaises(ValueError):
            emitter.validate_amaranth_ast("open('/etc/passwd')\n", "bad.py")
        with self.assertRaises(ValueError):
            emitter.validate_amaranth_ast("from subprocess import run\n", "bad.py")

        try:
            import amaranth  # noqa: F401
        except ImportError:
            self.skipTest("amaranth is not installed in this Python interpreter")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_default = root / "default.v"
            rc = emitter.main([
                "--src", str(REPO_ROOT / "src/main/python/amaranth_cfu/AgentCfuAmaranth.py"),
                "--out", str(out_default),
            ])
            self.assertEqual(rc, 0)
            verilog_text = out_default.read_text(encoding="utf-8")
            self.assertIn("module AgentCfuAmaranthCore", verilog_text)
            self.assertIn("module AgentCfuVerilog #(", verilog_text)

            # Upstream CFU-Playground idiom: `from amaranth_cfu import ...` + zero-arg `make_cfu()` + `simple_cfu({...})`
            pg_src = root / "pg_cfu.py"
            pg_src.write_text(
                "from amaranth import *\n"
                "from amaranth_cfu import InstructionBase, simple_cfu\n"
                "class AddOp(InstructionBase):\n"
                "    def elab(self, m):\n"
                "        m.d.comb += [self.output.eq(self.in0 + self.in1), self.done.eq(1)]\n"
                "def make_cfu():\n"
                "    return simple_cfu({1: AddOp()})\n",
                encoding="utf-8",
            )
            out_pg = root / "pg.v"
            rc_pg = emitter.main(["--src", str(pg_src), "--out", str(out_pg)])
            self.assertEqual(rc_pg, 0)
            self.assertIn("module AgentCfuVerilog #(", out_pg.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
