"""Fast offline unit tests for `--hw-lang verilog` mode."""

from __future__ import annotations

import shutil
import unittest
from pathlib import Path
from unittest import mock

from agents.cfu_design_agent import cli, prompts
from agents.cfu_design_agent.runtime import (
    coding_tools,
    commands,
    dependencies,
    policy as policy_mod,
    stage_services,
    tools,
)
from agents.cfu_design_agent.stages import context as context_stage
from agents.cfu_design_agent.stages.review import report as report_mod

REPO_ROOT = Path(__file__).resolve().parents[2]


class VerilogModeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.run_id = "test_verilog_mode_unit"
        self.run_root_rel = f"agents/generated/runs/{self.run_id}"
        self.run_dir = REPO_ROOT / self.run_root_rel
        shutil.rmtree(self.run_dir, ignore_errors=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.run_dir, ignore_errors=True)

    def test_cli_parses_hw_lang_default_and_verilog(self) -> None:
        parser = cli.build_parser()
        default_args = parser.parse_args(["--task", "test"])
        self.assertEqual(default_args.hw_lang, "spinal")
        verilog_args = parser.parse_args(["--task", "test", "--hw-lang", "verilog"])
        self.assertEqual(verilog_args.hw_lang, "verilog")

    def test_design_workspace_paths_and_redirect_isolation(self) -> None:
        spinal_map = tools.design_workspace_paths(self.run_root_rel)
        self.assertEqual(
            set(spinal_map.keys()),
            {
                "src/main/scala/vexiiriscv/soc/mico/AgentCfu.scala",
                "src/main/scala/vexiiriscv/soc/mico/AgentCfuFiber.scala",
            },
        )
        verilog_map = tools.design_workspace_paths(self.run_root_rel, hw_lang="verilog")
        self.assertEqual(
            verilog_map,
            {
                "src/main/scala/vexiiriscv/soc/mico/AgentCfuVerilog.v": (
                    f"{self.run_root_rel}/workspace/design/AgentCfuVerilog.v"
                )
            },
        )
        # Cross-language redirects must return empty.
        self.assertEqual(
            tools.redirect_target(
                "src/main/scala/vexiiriscv/soc/mico/AgentCfu.scala",
                self.run_root_rel,
                hw_lang="verilog",
            ),
            "",
        )
        self.assertEqual(
            tools.redirect_target(
                "src/main/scala/vexiiriscv/soc/mico/AgentCfuVerilog.v",
                self.run_root_rel,
                hw_lang="spinal",
            ),
            "",
        )
        self.assertEqual(
            tools.redirect_target(
                "src/main/scala/vexiiriscv/soc/mico/AgentCfuVerilog.v",
                self.run_root_rel,
                hw_lang="verilog",
            ),
            f"{self.run_root_rel}/workspace/design/AgentCfuVerilog.v",
        )

    def test_load_context_seeds_verilog_skeleton_and_blocks_scala_write(self) -> None:
        state = {
            "task": "Accelerate demo workload",
            "workdir": str(REPO_ROOT),
            "out_dir": "agents/generated",
            "run_id": self.run_id,
            "visibility": "standard",
            "hw_lang": "verilog",
            "dry_run": False,
            "apply_patch": True,
            "run_commands": True,
        }
        updated = context_stage.load_context(state)
        self.assertTrue(updated["gates"]["load_context"]["ok"])
        self.assertEqual(
            updated["design_files"],
            [f"{self.run_root_rel}/workspace/design/AgentCfuVerilog.v"],
        )
        seeded = self.run_dir / "workspace/design/AgentCfuVerilog.v"
        self.assertTrue(seeded.is_file())
        self.assertIn("module AgentCfuVerilog", seeded.read_text())
        self.assertFalse((self.run_dir / "workspace/design/AgentCfu.scala").exists())

        # Toolbox in verilog mode accepts AgentCfuVerilog.v and rejects AgentCfu.scala.
        toolbox = stage_services._toolbox_for_stage({**state, "run_root": self.run_root_rel}, "implementation")
        self.assertEqual(
            toolbox.resolve_target("src/main/scala/vexiiriscv/soc/mico/AgentCfuVerilog.v"),
            f"{self.run_root_rel}/workspace/design/AgentCfuVerilog.v",
        )
        with self.assertRaises(ValueError):
            toolbox.resolve_target("src/main/scala/vexiiriscv/soc/mico/AgentCfu.scala")
        with self.assertRaises(ValueError):
            toolbox.resolve_target(f"{self.run_root_rel}/workspace/design/AgentCfu.scala")

    def test_verilog_commands_policy_and_no_scala_overlay(self) -> None:
        state = {
            "workdir": str(REPO_ROOT),
            "run_root": self.run_root_rel,
            "agent_cfu": True,
            "hw_lang": "verilog",
            "isa_spec": {"datapath": {"vlen": 128, "xlen": 32, "regDepth": 2}, "memory": {"load": False, "store": False}},
        }
        expected_v = f"{self.run_root_rel}/workspace/design/AgentCfuVerilog.v"

        gen_cmds = commands.agent_cfu_overlay_commands(state, state["isa_spec"])
        self.assertEqual(len(gen_cmds), 1)
        joined_gen = " ".join(gen_cmds[0])
        self.assertIn(f"--agent-cfu-verilog {expected_v}", joined_gen)
        self.assertNotIn("AgentCfuSourceFilter", joined_gen)

        check_cmds = commands.agent_cfu_check_commands(state, check_index=1)
        self.assertEqual(len(check_cmds), 1)
        self.assertIn(f"--agent-cfu-verilog {expected_v}", " ".join(check_cmds[0]))
        self.assertNotIn("AgentCfuSourceFilter", " ".join(check_cmds[0]))

        cost_cmds = commands.agent_cfu_cost_commands(state)
        self.assertEqual(len(cost_cmds), 1)
        self.assertIn(f"--agent-cfu-verilog {expected_v}", " ".join(cost_cmds[0]))

        sim_cmds = commands.agent_cfu_sim_commands(state, state["isa_spec"], elf="sw/tests/demo.elf")
        self.assertEqual(len(sim_cmds), 1)
        self.assertIn(f"--agent-cfu-verilog {expected_v}", " ".join(sim_cmds[0]))

        # Policy must allow verilator_lint and yosys_lint in implementation and validation.
        policy = policy_mod.load_policy(REPO_ROOT)
        rtl_rel = f"{self.run_root_rel}/workspace/checks/hw/attempt_000/check_001/cfu_rtl/AgentCfu.v"
        lint_cmds = commands.agent_cfu_verilog_lint_commands(rtl_rel)
        self.assertEqual([cid for cid, _ in lint_cmds], ["verilator_lint", "yosys_lint"])
        for stage in ("implementation", "validation"):
            for cid, argv in lint_cmds:
                policy.check_command(stage, cid, argv, REPO_ROOT)

        # Policy must reject lint outside agents/generated/runs/.
        with self.assertRaises(policy_mod.PolicyError):
            policy.check_command("implementation", "verilator_lint", ["verilator", "--lint-only", "--top-module", "AgentCfu", "MiCoSoc.v"], REPO_ROOT)

    def test_verilog_skips_static_scala_integrity_lint_and_records_unchecked(self) -> None:
        state = {
            "task": "demo",
            "workdir": str(REPO_ROOT),
            "out_dir": "agents/generated",
            "run_id": self.run_id,
            "run_root": self.run_root_rel,
            "visibility": "standard",
            "hw_lang": "verilog",
            "dry_run": False,
            "apply_patch": True,
            "isa_contract": True,
            "isa_spec": {"commands": [{"name": "op", "function_id": 1, "subfunction_id": 0, "kind": "compute"}]},
        }
        context_stage.load_context(state)
        toolbox = stage_services._toolbox_for_stage(state, "implementation")
        evidence: dict = {}
        problems = stage_services.hardware_integrity_problems(state, toolbox, evidence=evidence)
        self.assertEqual(problems, [])
        self.assertEqual(evidence.get("hw_lang"), "verilog")
        self.assertFalse(evidence.get("checked"))
        self.assertTrue(evidence.get("source", {}).get("unchecked"))

    def test_verilog_prompts_and_report_render_verilog_surface(self) -> None:
        state = {
            "task": "Accelerate crc32",
            "run_root": self.run_root_rel,
            "hw_lang": "verilog",
            "status": "complete",
        }
        self.assertIn("AgentCfuVerilog.v", prompts.system_prompt(state))
        self.assertNotIn("AgentCfu.scala` is YOUR", prompts.system_prompt(state))
        self.assertEqual(prompts.system_prompt({"hw_lang": "spinal"}), prompts.SYSTEM_PROMPT)

        hw_prompt = prompts.hardware_prompt(
            "Accelerate crc32",
            {"name": "crc32"},
            "analysis",
            "contract",
            {"run_root": self.run_root_rel, "visibility": "extended", "files": {}},
            agent_tools=True,
            coding_tools=True,
            state=state,
        )
        self.assertIn("AgentCfuVerilog.v", hw_prompt)
        self.assertIn("Verilog-2005", hw_prompt)
        self.assertNotIn("src/main/scala/vexiiriscv/soc/mico/AgentCfu.scala", hw_prompt)

        report_text = report_mod.render_report(state)
        self.assertIn("Hardware language: verilog", report_text)

    def test_spinal_fingerprint_unchanged_and_verilog_fingerprint_distinct(self) -> None:
        base_state = {
            "workdir": str(REPO_ROOT),
            "run_root": self.run_root_rel,
            "isa_spec": {"commands": []},
        }
        fp_default = dependencies.input_fingerprints(base_state)
        fp_spinal = dependencies.input_fingerprints({**base_state, "hw_lang": "spinal"})
        fp_verilog = dependencies.input_fingerprints({**base_state, "hw_lang": "verilog"})
        self.assertEqual(fp_default["hw_build"], fp_spinal["hw_build"])
        self.assertNotEqual(fp_spinal["hw_build"], fp_verilog["hw_build"])

    def test_audit_hardware_result_runs_verilog_lint(self) -> None:
        state = {
            "workdir": str(REPO_ROOT),
            "run_root": self.run_root_rel,
            "hw_lang": "verilog",
            "isa_spec": {},
        }
        rtl = self.run_dir / "workspace/checks/hw/attempt_000/check_001/cfu_rtl/AgentCfu.v"
        rtl.parent.mkdir(parents=True, exist_ok=True)
        rtl.write_text("module AgentCfu; endmodule\n")
        (self.run_dir / "workspace/design").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "workspace/design/AgentCfuVerilog.v").write_text("module AgentCfuVerilog; endmodule\n")
        toolbox = stage_services._toolbox_for_stage(state, "implementation")

        with mock.patch(
            "agents.cfu_design_agent.runtime.effects.run_command",
            return_value={"returncode": 1, "stderr_tail": "%Error: syntax error", "command": "verilator --lint-only"},
        ) as run_mock:
            audited = coding_tools.audit_hardware_result(state, toolbox, {"returncode": 0}, rtl)
        self.assertEqual(audited["returncode"], 1)
        self.assertIn("syntax error", audited["stderr_tail"])
        self.assertEqual(run_mock.call_count, 1)


if __name__ == "__main__":
    unittest.main()
