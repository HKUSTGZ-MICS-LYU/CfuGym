"""Offline contract tests for the external coding agent comparison harness."""

from __future__ import annotations

import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import yaml

from agents.cfu_design_agent.benchmark import embench
from agents.cfu_design_agent.flow import outcome
from agents.cfu_design_agent.runtime import dependencies, provenance, request_usage
from agents.cfu_design_agent.runtime.request_audit import RequestAudit
from agents.cfu_design_agent.stages.implement import intrinsics
from agents.experiments.external_agents import cli, llm_proxy, runners, sandbox, verify_broker
from agents.experiments.external_agents.bin import cfu_container_init
from agents.experiments.harness import collection, reporting
from agents.tests.common import REPO_ROOT


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _seed_minimal_repo(root: Path) -> None:
    """Create a minimal self-contained repo tree with real policy + tiny Embench fixture."""
    (root / "agents" / "specs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        REPO_ROOT / "agents" / "specs" / "agent_access_policy.yaml",
        root / "agents" / "specs" / "agent_access_policy.yaml",
    )
    (root / "agents" / "llm_configs").mkdir(parents=True, exist_ok=True)
    (root / "agents" / "llm_configs" / "test-model.json").write_text(
        json.dumps({
            "name": "test-model",
            "model": "locked-test-model",
            "base_url": "http://127.0.0.1:1/v1",
            "api_key": "sk-test",
            "api_mode": "auto",
            "temperature": 0.2,
            "thinking": True,
            "reasoning_effort": "medium",
            "context_window_tokens": 65536,
            "output_reserve_tokens": 4096,
        }),
        encoding="utf-8",
    )

    # Denied/secret/meta files that MUST NEVER appear inside the sandbox
    (root / ".git").mkdir(parents=True, exist_ok=True)
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (root / "AGENTS.md").write_text("# secret repo guide\n", encoding="utf-8")
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "paper_draft.md").write_text("unpublished draft\n", encoding="utf-8")
    (root / "src" / "main" / "scala" / "vexiiriscv" / "soc" / "mico").mkdir(parents=True, exist_ok=True)
    (root / "src" / "main" / "scala" / "vexiiriscv" / "soc" / "mico" / "AgentCfu.scala").write_text(
        "package vexiiriscv.soc.mico\nclass AgentCfu {}\n", encoding="utf-8"
    )
    (root / "src" / "main" / "scala" / "vexiiriscv" / "soc" / "mico" / "AgentCfuFiber.scala").write_text(
        "package vexiiriscv.soc.mico\nclass AgentCfuFiber {}\n", encoding="utf-8"
    )
    (root / "src" / "main" / "scala" / "vexiiriscv" / "soc" / "mico" / "BitNetCfu.scala").write_text(
        "package vexiiriscv.soc.mico\nclass BitNetCfu {}\n", encoding="utf-8"
    )
    (root / "src" / "main" / "scala" / "vexiiriscv" / "soc" / "mico" / "VpuCfu.scala").write_text(
        "package vexiiriscv.soc.mico\nclass VpuCfu {}\n", encoding="utf-8"
    )
    (root / "agents" / "generated" / "runs" / "old-run").mkdir(parents=True, exist_ok=True)
    (root / "agents" / "generated" / "runs" / "old-run" / "report.md").write_text("old\n", encoding="utf-8")

    # Skills + template
    (root / "skills" / "cfu-designer" / "assets" / "templates").mkdir(parents=True, exist_ok=True)
    (root / "skills" / "cfu-designer" / "SKILL.md").write_text("# CFU Designer Skill\n", encoding="utf-8")
    (root / "skills" / "cfu-designer" / "assets" / "templates" / "cfu_intrinsics.h").write_text(
        "#ifndef CFU_INTRINSICS_H\n#define CFU_INTRINSICS_H\n#endif\n", encoding="utf-8"
    )

    # Minimal Embench crc32 + support + sw/embench board
    (root / "benchmarks" / "embench-iot" / "src" / "crc32").mkdir(parents=True, exist_ok=True)
    (root / "benchmarks" / "embench-iot" / "src" / "crc32" / "crc_32.c").write_text(
        '#include "support.h"\n'
        "#define LOCAL_SCALE_FACTOR 1\n"
        "static int crc_val = 0;\n"
        "static int crc_kernel(int x) { return x; }\n"
        "void initialise_benchmark(void) {}\n"
        "void warm_caches(int heat) { (void)heat; }\n"
        "int benchmark(void) { crc_val = crc_kernel(42); return crc_val; }\n"
        "int verify_benchmark(int res) {\n"
        "  int expected = 42;\n"
        "  return res == expected;\n"
        "}\n",
        encoding="utf-8",
    )
    sup = root / "benchmarks" / "embench-iot" / "support"
    sup.mkdir(parents=True, exist_ok=True)
    (sup / "support.h").write_text(
        "void initialise_board(void);\nvoid start_trigger(void);\nvoid stop_trigger(void);\n"
        "void initialise_benchmark(void);\nvoid warm_caches(int heat);\nint benchmark(void);\nint verify_benchmark(int res);\n",
        encoding="utf-8",
    )
    (sup / "main.c").write_text(
        '#include "support.h"\n'
        "int main(void) {\n"
        "  int correct;\n"
        "  initialise_board();\n"
        "  initialise_benchmark();\n"
        "  warm_caches(1);\n"
        "  start_trigger();\n"
        "  int result = benchmark();\n"
        "  stop_trigger();\n"
        "  correct = verify_benchmark (result);\n"
        "  return !correct;\n"
        "}\n",
        encoding="utf-8",
    )
    (sup / "beebsc.c").write_text("int beebsc_dummy(void) { return 0; }\n", encoding="utf-8")
    (sup / "beebsc.h").write_text("int beebsc_dummy(void);\n", encoding="utf-8")

    board = root / "sw" / "embench"
    board.mkdir(parents=True, exist_ok=True)
    (board / "boardsupport.c").write_text("void initialise_board(void) {}\nvoid start_trigger(void) {}\nvoid stop_trigger(void) {}\n", encoding="utf-8")
    (board / "boardsupport.h").write_text("#define CPU_MHZ 100\n", encoding="utf-8")
    (board / "embench_obs.h").write_text("#define EMBENCH_OBS_DUMMY 0\n", encoding="utf-8")
    lib_dir = root / "sw" / "MiCo-Lib" / "lib" / "rv32imc"
    lib_dir.mkdir(parents=True, exist_ok=True)
    (lib_dir / "librvfp.a").write_bytes(b"!<arch>\n")
    (root / "sw" / "extra_bad.a").write_bytes(b"!<arch>\n")


class SandboxIsolationTest(unittest.TestCase):
    def test_mask_and_splice_verifier(self) -> None:
        ref_c = (
            "#include <stdint.h>\n"
            "int benchmark(void) { return 7; }\n"
            "int verify_benchmark(int res) {\n"
            "  int secret_expected = 0x12345;\n"
            "  return res == secret_expected;\n"
            "}\n"
        )
        masked = sandbox.mask_verifier_compilable(ref_c)
        self.assertNotIn("0x12345", masked)
        self.assertIn("return 0;", masked)
        self.assertEqual(masked.count("\n"), ref_c.count("\n"))

        edited = masked.replace("return 7;", "return cfu_op();")
        spliced = sandbox.splice_verifier_from_reference(edited, ref_c)
        self.assertIn("return cfu_op();", spliced)
        self.assertIn("int secret_expected = 0x12345;", spliced)

        with self.assertRaises(ValueError):
            sandbox.splice_verifier_from_reference("int benchmark(void) { return 0; }", ref_c)

    def test_materialize_sandbox_enforces_policy_and_visibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo"
            _seed_minimal_repo(repo)
            run_root = "agents/generated/runs/test-vis-run"
            (repo / run_root / "workspace" / "design").mkdir(parents=True, exist_ok=True)
            (repo / run_root / "workspace" / "design" / "AgentCfu.scala").write_text("class AgentCfu {}\n", encoding="utf-8")
            (repo / run_root / "workspace" / "design" / "AgentCfuFiber.scala").write_text("class AgentCfuFiber {}\n", encoding="utf-8")
            (repo / run_root / "workspace" / "embench_crc32" / "cfu" / "src").mkdir(parents=True, exist_ok=True)
            (repo / run_root / "workspace" / "embench_crc32" / "cfu" / "src" / "crc_32.c").write_text(
                (repo / "benchmarks" / "embench-iot" / "src" / "crc32" / "crc_32.c").read_text(),
                encoding="utf-8",
            )

            state = {
                "profile_result": {"cycles": 1000},
                "embench_profiles": {"reference": {"crc32": {"cycles": 1000}}, "profile": {"regions": []}},
                "benchmark_project": {"measurement": {"protocol": "cold_single_invocation_v2"}},
                "hot_spot": "benchmark",
            }
            layout_std = sandbox.materialize_sandbox(
                workdir=repo,
                run_id="test-vis-run",
                host_run_root=run_root,
                benchmark="crc32",
                state=state,
                visibility="standard",
                sandbox_root=tmp_path / "sb_std",
            )
            self.assertTrue((layout_std.repo_dir / "src/main/scala/vexiiriscv/soc/mico/AgentCfu.scala").is_file())
            self.assertTrue((layout_std.repo_dir / "skills/cfu-designer/SKILL.md").is_file())
            self.assertFalse((layout_std.repo_dir / "src/main/scala/vexiiriscv/soc/mico/BitNetCfu.scala").exists())
            self.assertFalse((layout_std.repo_dir / "src/main/scala/vexiiriscv/soc/mico/VpuCfu.scala").exists())
            self.assertFalse((layout_std.repo_dir / ".git").exists())
            self.assertFalse((layout_std.repo_dir / "AGENTS.md").exists())
            self.assertFalse((layout_std.repo_dir / "docs").exists())
            self.assertFalse((layout_std.repo_dir / "agents/generated").exists())
            # sw/MiCo-Lib/lib/*.a is allowlisted while generic *.a remains denied
            self.assertTrue((layout_std.repo_dir / "sw/MiCo-Lib/lib/rv32imc/librvfp.a").is_file())
            self.assertFalse((layout_std.repo_dir / "sw/extra_bad.a").exists())
            self.assertTrue((layout_std.bin_dir / "cfu-check-hw").is_file())
            argv = sandbox.build_sandbox_command(layout_std, ['true'], backend='bwrap')
            self.assertIn('--clearenv', argv)
            with self.assertRaises(FileExistsError):
                sandbox.materialize_sandbox(workdir=repo, run_id='other', host_run_root=run_root,
                                            benchmark='crc32', state=state, sandbox_root=layout_std.root_dir)
            self.assertTrue(layout_std.task_file.is_file())

            # Masked verifier inside both repo and writable workspace
            sb_repo_c = (layout_std.repo_dir / "benchmarks/embench-iot/src/crc32/crc_32.c").read_text()
            sb_ws_c = (layout_std.workspace_dir / "embench_crc32/cfu/src/crc_32.c").read_text()
            self.assertNotIn("expected = 42", sb_repo_c)
            self.assertNotIn("expected = 42", sb_ws_c)
            self.assertIn("return 0;", sb_ws_c)
            task_text = layout_std.task_file.read_text()
            self.assertIn("skills/cfu-designer/", task_text)
            self.assertIn("BUILD=../workspace/build_crc32_cfu", task_text)
            self.assertIn("cfu-check-hw", task_text)
            self.assertIn("LOCAL_SCALE_FACTOR", task_text)
            self.assertIn("initialise_benchmark()", task_text)

            # basic visibility hides skills/cfu-designer/
            layout_basic = sandbox.materialize_sandbox(
                workdir=repo,
                run_id="test-vis-basic",
                host_run_root=run_root,
                benchmark="crc32",
                state=state,
                visibility="basic",
                sandbox_root=tmp_path / "sb_basic",
            )
            self.assertFalse((layout_basic.repo_dir / "skills/cfu-designer/SKILL.md").exists())
            self.assertNotIn("skills/cfu-designer/", layout_basic.task_file.read_text())

            bwrap_cmd = sandbox.build_sandbox_command(layout_std, ["echo", "hi"], backend="bwrap")
            self.assertIn("--unshare-net", bwrap_cmd)
            self.assertIn("--ro-bind", bwrap_cmd)
            home_idx = bwrap_cmd.index("/home/sandbox")
            for cache_dest in ("/home/sandbox/.cache/coursier", "/home/sandbox/.ivy2/cache"):
                if cache_dest in bwrap_cmd:
                    self.assertGreater(bwrap_cmd.index(cache_dest), home_idx)
            docker_cmd = sandbox.build_sandbox_command(layout_std, ["echo", "hi"], backend="docker")
            self.assertIn("--network", docker_cmd)
            self.assertIn("none", docker_cmd)


class LlmProxyAndAuditTest(unittest.TestCase):
    def test_proxy_protocols_model_lock_audit_and_budget_killswitch(self) -> None:
        recorded_upstream: list[dict] = []

        class _FakeUpstreamHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or "0")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                recorded_upstream.append({"path": self.path, "payload": payload})
                if self.path.endswith("/responses"):
                    self.send_response(404)
                    self.end_headers()
                    self.wfile.write(b'{"error":"no responses"}')
                    return
                has_tools = bool(payload.get("tools"))
                resp = {
                    "id": "chatcmpl-fake-1",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": payload["model"],
                    "choices": [{
                        "index": 0,
                        "message": (
                            {
                                "role": "assistant",
                                "content": None,
                                "reasoning_content": "thinking step",
                                "tool_calls": [{
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": '{"path":"TASK.md"}'},
                                }],
                            }
                            if has_tools
                            else {"role": "assistant", "content": "OK"}
                        ),
                        "finish_reason": "tool_calls" if has_tools else "stop",
                    }],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 40,
                        "total_tokens": 140,
                        "prompt_tokens_details": {"cached_tokens": 25},
                    },
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        up_server = HTTPServer(("127.0.0.1", 0), _FakeUpstreamHandler)
        up_port = up_server.server_port
        up_thread = threading.Thread(target=up_server.serve_forever, daemon=True)
        up_thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                workdir = tmp_path / "repo"
                run_dir = workdir / "agents" / "generated" / "runs" / "proxy-test"
                run_dir.mkdir(parents=True, exist_ok=True)
                sock_path = tmp_path / "llm.sock"

                cfg = {
                    "name": "test-cfg",
                    "model": "locked-target-model",
                    "base_url": f"http://127.0.0.1:{up_port}/v1",
                    "api_key": "sk-secret-key",
                    "api_mode": "auto",
                    "temperature": 0.3,
                    "thinking": True,
                    "reasoning_effort": "medium",
                    "output_reserve_tokens": 2048,
                }
                audit = RequestAudit(run_dir, workdir)
                budget = llm_proxy.BudgetPolicy(max_total_tokens=400, max_llm_calls=5)
                proxy = llm_proxy.LlmProxy(llm_cfg=cfg, budget=budget, audit=audit, listen_sock=sock_path)

                with proxy:
                    bridge_server, bridge_port = cfu_container_init._start_tcp_to_uds_bridge(
                        "127.0.0.1", 0, str(sock_path)
                    )
                    try:
                        # 1. Direct OpenAI chat completions (client tries wrong model)
                        conn = http.client.HTTPConnection("127.0.0.1", bridge_port, timeout=5)
                        conn.request(
                            "POST",
                            "/v1/chat/completions",
                            body=json.dumps({
                                "model": "sneaky-other-model",
                                "messages": [{"role": "user", "content": "hi"}],
                            }),
                            headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"},
                        )
                        r1 = conn.getresponse()
                        d1 = json.loads(r1.read().decode("utf-8"))
                        conn.close()
                        self.assertEqual(r1.status, 200)
                        self.assertEqual(d1["model"], "locked-target-model")

                        # 2. Codex Responses API -> auto fallback to Chat Completions (SSE stream)
                        conn = http.client.HTTPConnection("127.0.0.1", bridge_port, timeout=5)
                        conn.request(
                            "POST",
                            "/v1/responses",
                            body=json.dumps({
                                "model": "gpt-other",
                                "instructions": "Be concise",
                                "input": "say ok",
                                "stream": True,
                            }),
                            headers={"Content-Type": "application/json"},
                        )
                        r2 = conn.getresponse()
                        sse_bytes = r2.read().decode("utf-8")
                        conn.close()
                        self.assertEqual(r2.status, 200)
                        self.assertIn("event: response.completed", sse_bytes)

                        # 3. Claude Code Anthropic /v1/messages (client requests haiku, gets locked model + tool_use)
                        conn = http.client.HTTPConnection("127.0.0.1", bridge_port, timeout=5)
                        conn.request(
                            "POST",
                            "/v1/messages",
                            body=json.dumps({
                                "model": "claude-3-5-haiku-20241022",
                                "system": "sys",
                                "messages": [{"role": "user", "content": "read task"}],
                                "tools": [{
                                    "name": "read_file",
                                    "description": "read",
                                    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
                                }],
                            }),
                            headers={"Content-Type": "application/json"},
                        )
                        r3 = conn.getresponse()
                        d3 = json.loads(r3.read().decode("utf-8"))
                        conn.close()
                        self.assertEqual(r3.status, 200)
                        self.assertEqual(d3["model"], "locked-target-model")
                        self.assertEqual(d3["stop_reason"], "tool_use")
                        self.assertTrue(any(b.get("type") == "tool_use" and b.get("name") == "read_file" for b in d3["content"]))
                        self.assertEqual(d3["usage"]["cache_read_input_tokens"], 25)
                        self.assertEqual(d3["usage"]["input_tokens"], 75)

                        # Cumulative tokens = 3 * 140 = 420 >= 400 -> budget exhausted!
                        self.assertTrue(proxy.exhausted_event.is_set())

                        # 4. Next request must be killed with HTTP 429
                        conn = http.client.HTTPConnection("127.0.0.1", bridge_port, timeout=5)
                        conn.request(
                            "POST",
                            "/v1/messages",
                            body=json.dumps({"model": "x", "messages": [{"role": "user", "content": "more"}]}),
                            headers={"Content-Type": "application/json"},
                        )
                        r4 = conn.getresponse()
                        d4 = json.loads(r4.read().decode("utf-8"))
                        conn.close()
                        self.assertEqual(r4.status, 429)
                        self.assertEqual(d4["error"]["type"], "budget_exhausted")
                    finally:
                        bridge_server.shutdown()
                        bridge_server.server_close()

                # Verify all upstream calls received locked model
                chat_calls = [c for c in recorded_upstream if c["path"].endswith("/chat/completions")]
                self.assertEqual(len(chat_calls), 3)
                for call in chat_calls:
                    self.assertEqual(call["payload"]["model"], "locked-target-model")

                # Verify RequestAudit compatibility with request_usage.load_request_usage
                audit_path = run_dir / "request_audit.jsonl"
                self.assertEqual(os.stat(audit_path).st_mode & 0o777, 0o600)
                warnings: list[str] = []
                loaded = request_usage.load_request_usage(audit_path, warnings)
                self.assertTrue(loaded["usage_complete"], f"warnings={warnings}")
                self.assertEqual(loaded["calls"], 3)
                self.assertEqual(loaded["input_tokens"], 300)
                self.assertEqual(loaded["output_tokens"], 120)
                self.assertEqual(loaded["cached_input_tokens"], 75)
                self.assertEqual(loaded["total_tokens"], 420)
        finally:
            up_server.shutdown()
            up_server.server_close()


class VerifyBrokerEndToEndOfflineTest(unittest.TestCase):
    def test_broker_objectives_and_closed_session(self):
        state = {'gates': {'sim': {'speedup_x100': 200, 'reference_cycles': 20000,
                                  'cfu_cycles': 10000, 'timing_ok': True}}}
        broker = verify_broker.VerifyBroker(state=state, sandbox_layout=mock.Mock(), listen_sock=Path('sock'),
                                             max_submissions=5, loop=True, loop_objective='performance')
        with mock.patch.object(verify_broker.flow_optimize, '_cost_metric', return_value={'cells': 100}):
            first = broker._round_entry(1, '', True)
        broker.state['optimization_rounds'] = [first]
        with mock.patch.object(verify_broker.flow_optimize, '_cost_metric', return_value={'cells': 200}):
            self.assertFalse(broker._round_entry(2, '', True)['improved'])
            broker.state['gates']['sim']['cfu_cycles'] = 9999
            self.assertTrue(broker._round_entry(2, '', True)['improved'])
            broker.loop_objective = 'cost'
            self.assertFalse(broker._round_entry(2, '', True)['improved'])
        self.assertFalse(broker.handle_request({'action': 'unknown'})['ok'])
        broker.completed_event.set()
        self.assertEqual(broker.handle_request({'action': 'check_hw'})['status'], 'session_closed')

    def test_submit_lifecycle_and_harness_collection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo"
            _seed_minimal_repo(repo)
            run_id = "ext-e2e-001"
            exp_id = "ext-exp-001"
            sb_root = tmp_path / "sandbox"

            def fake_profile_embench(state):
                run_root = state["run_root"]
                toolbox_dir = repo / run_root / "05_profile"
                toolbox_dir.mkdir(parents=True, exist_ok=True)
                (toolbox_dir / "embench_profile.yaml").write_text("reference:\n  cycles: 1000\n", encoding="utf-8")
                return {
                    "profile_result": {"cycles": 1000, "regions": [{"name": "benchmark", "cycles": 900}]},
                    "embench_profiles": {
                        "reference": {"crc32": {"cycles": 1000, "verify": 1, "result": 1}},
                        "profile": {"regions": [{"name": "benchmark", "cycles": 900}]},
                    },
                    "observation_report": {"regions": [{"name": "benchmark", "cycles": 900}]},
                    "stage_jobs": "hotspot",
                    **outcome.stage_result(state, rung="profile", ok=True, skipped=False, history="Mocked profile"),
                }

            submit_attempt = {"count": 0}

            def fake_generate_soc(state):
                submit_attempt["count"] += 1
                idx = submit_attempt["count"]
                verify_submissions = int(state.get("verify_submissions", 0) or 0) + 1
                ok = idx >= 2
                # Verify that optional cfu_config.yaml propagated into isa_spec on submission 2
                if ok:
                    self.assertEqual((state.get("isa_spec") or {}).get("memory"), {"load": False, "store": False})
                return {
                    "verify_submissions": verify_submissions,
                    "validation_results": [{
                        "rung": "hw_build",
                        "command": "sbt MiCoSocGen",
                        "returncode": 0 if ok else 1,
                        "stderr_tail": "" if ok else "scala compile error on line 3",
                    }],
                    "errors": [] if ok else ["SoC generation failed"],
                    **outcome.stage_result(
                        state, rung="hw_build", ok=ok, skipped=False,
                        next="build_sw" if ok else "review_and_route",
                        errors=[] if ok else ["SoC generation failed"],
                        history="Mocked hw_build",
                    ),
                }

            def fake_build_sw(state):
                return {
                    "validation_results": [{"rung": "sw_build", "command": "make compile", "returncode": 0}],
                    **outcome.stage_result(state, rung="sw_build", ok=True, skipped=False, next="simulate", history="Mocked sw_build"),
                }

            def fake_validate_candidate(state):
                run_root = state["run_root"]
                fp = dependencies.input_fingerprints(state)
                ev_id = "eval-000001-mock"
                sim_payload = {
                    "status": "passed",
                    "terminal_reason": "passed",
                    "reference_cycles": 1000,
                    "cfu_cycles": 200,
                    "speedup_x100": 500,
                    "reference_result": 1,
                    "cfu_result": 1,
                    "correctness_ok": True,
                    "timing_ok": True,
                    "performance_valid": True,
                    "measurement": {"protocol": "cold_single_invocation_v2"},
                    "measurement_protocol": "cold_single_invocation_v2",
                    "performance_provenance": provenance.candidate_provenance(state),
                    "evaluation_id": ev_id,
                    "input_sha256": fp["sim"],
                    "commands": [{
                        "rung": "sim",
                        "command": "sbt MiCoSocSim",
                        "returncode": 0,
                        "parsed": {"verify": {"status": "pass", "benchmark": "crc32", "verify": 1, "result": 1}},
                    }],
                }
                sim_yaml = repo / run_root / "10_validation" / "sim.yaml"
                sim_yaml.parent.mkdir(parents=True, exist_ok=True)
                sim_text = yaml.safe_dump(sim_payload, sort_keys=False)
                sim_yaml.write_text(sim_text, encoding="utf-8")
                digest = hashlib.sha256(sim_text.encode("utf-8")).hexdigest()
                ver_dir = repo / run_root / "10_validation" / "versions"
                ver_dir.mkdir(parents=True, exist_ok=True)
                (ver_dir / f"sim.yaml.{digest}").write_text(sim_text, encoding="utf-8")

                cost_payload = {
                    "status": "passed",
                    "backend": "yosys",
                    "commands": [{
                        "rung": "cost",
                        "command": "python3 skills/cfu-designer/scripts/yosys_cost_report.py",
                        "returncode": 0,
                        "parsed": {"cost": {"top": "AgentCfu", "cells": 320, "wire_bits": 600, "memories": 0, "memory_bits": 0}},
                    }],
                }
                cost_yaml = repo / run_root / "11_cost" / "result.yaml"
                cost_yaml.parent.mkdir(parents=True, exist_ok=True)
                cost_yaml.write_text(yaml.safe_dump(cost_payload, sort_keys=False), encoding="utf-8")

                return {
                    "evaluation_id": ev_id,
                    "gates": {
                        **(state.get("gates") or {}),
                        "sim": {
                            "ok": True,
                            "skipped": False,
                            "terminal_reason": "passed",
                            "reference_cycles": 1000,
                            "cfu_cycles": 200,
                            "speedup_x100": 500,
                            "reference_result": 1,
                            "cfu_result": 1,
                            "correctness_ok": True,
                            "timing_ok": True,
                            "performance_valid": True,
                            "measurement": {"protocol": "cold_single_invocation_v2"},
                            "measurement_protocol": "cold_single_invocation_v2",
                            "performance_provenance": provenance.candidate_provenance(state),
                            "verify_submission": state.get("verify_submissions"),
                            "evidence_epoch": dict(state.get("repair_evidence_epoch") or {}),
                            "evaluation_id": ev_id,
                            "input_sha256": fp["sim"],
                        },
                        "cost": {
                            "ok": True,
                            "skipped": False,
                            "backend": "yosys",
                            "metrics": {"top": "AgentCfu", "cells": 320, "wire_bits": 600, "memories": 0, "memory_bits": 0},
                            "verify_submission": state.get("verify_submissions"),
                            "evidence_epoch": dict(state.get("repair_evidence_epoch") or {}),
                            "evaluation_id": ev_id,
                            "input_sha256": fp["cost"],
                        },
                    },
                }

            # Fake agent script run inside local sandbox: exercises bridge + cfu-submit twice + budget exhaustion
            agent_script = tmp_path / "fake_agent.py"
            agent_script.write_text(
                "import http.client, json, os, subprocess, sys\n"
                "from pathlib import Path\n"
                "ws = Path('workspace')\n"
                "# 1. Talk to LLM proxy via TCP-to-UDS bridge\n"
                "port = int(os.environ['CFUGYM_PROXY_PORT'])\n"
                "conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)\n"
                "conn.request('POST', '/v1/chat/completions', body=json.dumps({'model':'any','messages':[{'role':'user','content':'go'}]}), headers={'Content-Type':'application/json'})\n"
                "resp = conn.getresponse()\n"
                "assert resp.status == 200, f'unexpected llm status {resp.status}'\n"
                "resp.read()\n"
                "conn.close()\n"
                "# 2. Submission 1 (expected to fail hw_build)\n"
                "(ws / 'design' / 'AgentCfu.scala').write_text('package vexiiriscv.soc.mico\\nclass AgentCfu { /* v1 */ }\\n')\n"
                "c_path = ws / 'embench_crc32' / 'cfu' / 'src' / 'crc_32.c'\n"
                "c_path.write_text(c_path.read_text().replace('static int crc_kernel(int x) { return x; }', 'static int crc_kernel(int x) { return cfu_crc(x); }'))\n"
                "r1 = subprocess.run(['cfu-submit', '--note', 'try1'], check=False)\n"
                "assert r1.returncode == 1, f'expected rc=1 got {r1.returncode}'\n"
                "# 3. Submission 2 with cfu_config.yaml (expected to pass)\n"
                "(ws / 'design' / 'AgentCfu.scala').write_text('package vexiiriscv.soc.mico\\nclass AgentCfu { /* v2 */ }\\n')\n"
                "(ws / 'cfu_config.yaml').write_text('memory:\\n  load: false\\n  store: false\\n')\n"
                "r2 = subprocess.run(['cfu-submit', '--note', 'try2'], check=False)\n"
                "assert r2.returncode == 0, f'expected rc=0 got {r2.returncode}'\n"
                "# 4. Submission 3 exceeds max_iters=2 -> rc=2\n"
                "r3 = subprocess.run(['cfu-submit', '--note', 'try3'], check=False)\n"
                "assert r3.returncode == 2, f'expected rc=2 got {r3.returncode}'\n",
                encoding="utf-8",
            )

            class _FakeUp(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    return

                def do_POST(self):
                    length = int(self.headers.get("Content-Length") or "0")
                    self.rfile.read(length)
                    raw = json.dumps({
                        "id": "c1", "object": "chat.completion", "model": "locked-test-model",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70, "prompt_tokens_details": {"cached_tokens": 10}},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            up_srv = HTTPServer(("127.0.0.1", 0), _FakeUp)
            up_thread = threading.Thread(target=up_srv.serve_forever, daemon=True)
            up_thread.start()
            try:
                # Point test-model.json base_url to local fake server
                cfg_path = repo / "agents" / "llm_configs" / "test-model.json"
                cfg_data = json.loads(cfg_path.read_text())
                cfg_data["base_url"] = f"http://127.0.0.1:{up_srv.server_port}/v1"
                cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

                with (
                    mock.patch("agents.cfu_design_agent.stages.profile.profile_embench", side_effect=fake_profile_embench),
                    mock.patch.dict(sys.modules["agents.cfu_design_agent.graph"].__dict__, {"profile_embench": fake_profile_embench}),
                    mock.patch.object(verify_broker.soc, "generate_soc", side_effect=fake_generate_soc),
                    mock.patch.object(verify_broker.software, "build_sw", side_effect=fake_build_sw),
                    mock.patch.object(verify_broker.parallel, "validate_candidate", side_effect=fake_validate_candidate),
                ):
                    # Patch python_nodes inside graph module for run_profile_only
                    with mock.patch("agents.cfu_design_agent.graph.python_nodes") as mock_nodes:
                        from agents.cfu_design_agent import graph as cfu_graph
                        real_nodes = {
                            "load_context": cfu_graph.load_context,
                            "ingest_input": cfu_graph.ingest_input,
                            "route_input": cfu_graph.route_input,
                            "prepare_embench_benchmark": cfu_graph.prepare_embench_benchmark_node,
                            "profile_embench": fake_profile_embench,
                            "extract_hotspot": cfu_graph.extract_hotspot,
                        }
                        mock_nodes.return_value = real_nodes

                        cfg = cli.ExternalAgentConfig(
                            agent="custom",
                            llm_config="test-model",
                            benchmark="crc32",
                            run_id=run_id,
                            workdir=repo,
                            exp_id=exp_id,
                            max_iters=2,
                            sandbox="local",
                            proxy_port=0,
                            custom_cmd=[sys.executable, str(agent_script)],
                            sandbox_root=sb_root,
                        )
                        result = cli.run_external_agent(cfg)

                state = result["state"]
                self.assertEqual(result["run_meta"]["exit_code"], 0)
                self.assertEqual(state["status"], "complete")
                self.assertEqual(state["verify_submissions"], 2)

                # Verify verify_benchmark was spliced back intact into Host cfu/src/crc_32.c
                host_cfu_c = (repo / state["run_root"] / "workspace/embench_crc32/cfu/src/crc_32.c").read_text()
                self.assertIn("int expected = 42;", host_cfu_c)
                self.assertIn("cfu_crc(x)", host_cfu_c)

                # Verify harness collection & aggregation work cleanly with zero warnings about ablation
                exp_dir = repo / "agents" / "generated" / "experiments" / exp_id
                run_dir = exp_dir / "runs" / run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "stdout.log").write_text(result["cli_stdout"], encoding="utf-8")
                (run_dir / "stderr.log").write_text("", encoding="utf-8")
                job = {
                    "model": "custom:test-model",
                    "benchmark": "crc32",
                    "repeat": 1,
                    "layer": "ext-custom",
                    "ablation_flags": ("--no-isa-contract", "--no-conformance", "--no-llvm-ir"),
                    "hw_lang": "spinal",
                    "visibility": "standard",
                }
                rec = collection.collect_record(
                    exp_id, job, run_id, run_dir, repo / state["run_root"], meta=result["run_meta"]
                )
                collection.save_record(rec, run_dir)
                self.assertEqual(rec["status"], "complete")
                self.assertEqual(rec["attempt_index"], 2)
                self.assertEqual(rec["token_calls"], 1)
                self.assertEqual(rec["token_total"], 70)
                self.assertEqual(rec["speedup_x100"], 500)
                self.assertEqual(rec["yosys_cells"], 320)
                self.assertNotIn("ablation mismatch", rec.get("parse_warnings", ""))

                agg = reporting.aggregate(exp_dir, {"exp_id": exp_id, "layers": {"ext-custom": {"adds": "custom", "flags": job["ablation_flags"]}}})
                self.assertEqual(agg["records"], 1)
                self.assertTrue((exp_dir / "results" / "runs.csv").is_file())
                self.assertTrue((exp_dir / "results" / "pass_at_k.csv").is_file())
                self.assertTrue((exp_dir / "results" / "summary.md").is_file())
            finally:
                up_srv.shutdown()
                up_srv.server_close()

    def test_verify_broker_blocks_submit_during_plan_phase(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            layout = sandbox.SandboxLayout(
                run_id="plan-gate-test",
                root_dir=tmp_path,
                repo_dir=tmp_path / "repo",
                workspace_dir=tmp_path / "workspace",
                sockets_dir=tmp_path / "sockets",
                llm_sock=tmp_path / "sockets" / "llm.sock",
                submit_sock=tmp_path / "sockets" / "submit.sock",
                agent_home=tmp_path / "agent_home",
                tmp_dir=tmp_path / "tmp",
                task_file=tmp_path / "workspace" / "TASK.md",
            )
            broker = verify_broker.VerifyBroker(
                state={"workdir": str(tmp_path), "run_root": "agents/generated/runs/plan-gate-test",
                       "benchmark_name": "crc32", "verify_submissions": 0},
                sandbox_layout=layout,
                listen_sock=layout.submit_sock,
                max_submissions=3,
            )
            broker.allow_submit = False
            resp = broker.handle_request({"action": "submit", "note": "should fail"})
            self.assertFalse(resp["ok"])
            self.assertEqual(resp["status"], "plan_phase_readonly")
            self.assertEqual(resp["exit_code"], 1)
            self.assertEqual(broker.state["verify_submissions"], 0)

    def test_cfu_check_hw_runs_without_consuming_submission_quota(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo"
            _seed_minimal_repo(repo)
            run_root = "agents/generated/runs/check-hw-test"
            (repo / run_root / "workspace" / "design").mkdir(parents=True, exist_ok=True)
            (repo / run_root / "workspace" / "design" / "AgentCfu.scala").write_text("class AgentCfu {}\n", encoding="utf-8")
            (repo / run_root / "workspace" / "design" / "AgentCfuFiber.scala").write_text("class AgentCfuFiber {}\n", encoding="utf-8")
            layout = sandbox.SandboxLayout(
                run_id="check-hw-test",
                root_dir=tmp_path / "sb",
                repo_dir=tmp_path / "sb" / "repo",
                workspace_dir=tmp_path / "sb" / "workspace",
                sockets_dir=tmp_path / "sb" / "sockets",
                llm_sock=tmp_path / "sb" / "sockets" / "llm.sock",
                submit_sock=tmp_path / "sb" / "sockets" / "submit.sock",
                agent_home=tmp_path / "sb" / "agent_home",
                tmp_dir=tmp_path / "sb" / "tmp",
                task_file=tmp_path / "sb" / "workspace" / "TASK.md",
            )
            (layout.workspace_dir / "design").mkdir(parents=True, exist_ok=True)
            (layout.workspace_dir / "design" / "AgentCfu.scala").write_text("class AgentCfu { /* ok */ }\n", encoding="utf-8")
            (layout.workspace_dir / "design" / "AgentCfuFiber.scala").write_text("class AgentCfuFiber {}\n", encoding="utf-8")
            layout.sockets_dir.mkdir(parents=True, exist_ok=True)

            state = {
                "workdir": str(repo),
                "run_root": run_root,
                "benchmark_name": "crc32",
                "hw_lang": "spinal",
                "verify_submissions": 0,
                "apply_patch": True,
                "run_commands": True,
                "dry_run": False,
            }
            broker = verify_broker.VerifyBroker(
                state=state,
                sandbox_layout=layout,
                listen_sock=layout.submit_sock,
                max_submissions=3,
            )

            def fake_run_command(st, tb, argv, *, stage, rung, command_id="", timeout=1800, mutate=True):
                self.assertEqual(command_id, "cfu_check_agent")
                out_dir = repo / run_root / "workspace" / "checks" / "hw" / "attempt_001"
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "AgentCfu.v").write_text("module AgentCfu(); endmodule\n", encoding="utf-8")
                return {"rung": rung, "command": "sbt GenAgentCfu", "returncode": 0}

            with broker, mock.patch.object(verify_broker.effects, "run_command", side_effect=fake_run_command):
                proc = subprocess.run(
                    [sys.executable, str(sandbox.container_init_script_path()), "--check-hw", "--submit-sock", str(layout.submit_sock)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertIn("cfu-check-hw status=passed", proc.stdout)
            self.assertIn("workspace/checks/AgentCfu.v", proc.stdout)
            self.assertTrue((layout.workspace_dir / "checks" / "AgentCfu.v").is_file())
            self.assertEqual(broker.state["verify_submissions"], 0)


class RunnerInvocationTest(unittest.TestCase):
    def test_codex_and_claude_invocations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            layout = sandbox.SandboxLayout(
                run_id="runner-test",
                root_dir=tmp_path,
                repo_dir=tmp_path / "repo",
                workspace_dir=tmp_path / "workspace",
                sockets_dir=tmp_path / "sockets",
                llm_sock=tmp_path / "sockets" / "llm.sock",
                submit_sock=tmp_path / "sockets" / "submit.sock",
                agent_home=tmp_path / "agent_home",
                tmp_dir=tmp_path / "tmp",
                task_file=tmp_path / "workspace" / "TASK.md",
                bin_dir=tmp_path / "bin",
            )
            for d in (layout.repo_dir, layout.workspace_dir, layout.sockets_dir, layout.agent_home, layout.tmp_dir, layout.bin_dir):
                d.mkdir(parents=True, exist_ok=True)
            llm_cfg = {"model": "DeepSeek-V4-Flash", "thinking": True, "reasoning_effort": "high"}

            codex_inv = runners.build_codex_invocation(layout, llm_cfg, backend="bwrap", proxy_port=18181)
            self.assertIn("--ephemeral", codex_inv.inner_cmd)
            self.assertNotIn("--ignore-user-config", codex_inv.inner_cmd)
            self.assertIn("--ignore-rules", codex_inv.inner_cmd)
            self.assertIn("--skip-git-repo-check", codex_inv.inner_cmd)
            toml_text = Path(codex_inv.extra["config_toml"]).read_text()
            self.assertIn('model = "DeepSeek-V4-Flash"', toml_text)
            self.assertIn('base_url = "http://127.0.0.1:18181/v1"', toml_text)
            self.assertIn('model_reasoning_effort = "high"', toml_text)

            claude_inv = runners.build_claude_invocation(layout, llm_cfg, backend="docker", proxy_port=18182)
            self.assertEqual(claude_inv.env["ANTHROPIC_MODEL"], "DeepSeek-V4-Flash")
            self.assertEqual(claude_inv.env["ANTHROPIC_DEFAULT_HAIKU_MODEL"], "DeepSeek-V4-Flash")
            self.assertEqual(claude_inv.env["ANTHROPIC_DEFAULT_SONNET_MODEL"], "DeepSeek-V4-Flash")
            self.assertEqual(claude_inv.env["ANTHROPIC_DEFAULT_OPUS_MODEL"], "DeepSeek-V4-Flash")
            self.assertEqual(claude_inv.env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:18182")
            self.assertIn("--disallowedTools", claude_inv.inner_cmd)
            self.assertIn("WebSearch,WebFetch", claude_inv.inner_cmd)
            self.assertIn("--network", claude_inv.sandbox_cmd)
            self.assertIn("none", claude_inv.sandbox_cmd)

    def test_codex_and_claude_plan_first_invocations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            layout = sandbox.SandboxLayout(
                run_id="plan-runner-test",
                root_dir=tmp_path,
                repo_dir=tmp_path / "repo",
                workspace_dir=tmp_path / "workspace",
                sockets_dir=tmp_path / "sockets",
                llm_sock=tmp_path / "sockets" / "llm.sock",
                submit_sock=tmp_path / "sockets" / "submit.sock",
                agent_home=tmp_path / "agent_home",
                tmp_dir=tmp_path / "tmp",
                task_file=tmp_path / "workspace" / "TASK.md",
                bin_dir=tmp_path / "bin",
            )
            for d in (layout.repo_dir, layout.workspace_dir, layout.sockets_dir, layout.agent_home, layout.tmp_dir, layout.bin_dir):
                d.mkdir(parents=True, exist_ok=True)
            layout.task_file.write_text("# Task\nAccelerate crc32.\n", encoding="utf-8")
            llm_cfg = {"model": "DeepSeek-V4-Flash", "thinking": True, "reasoning_effort": "high"}

            plan_c, exec_c = runners.build_codex_plan_invocations(layout, llm_cfg, backend="bwrap", proxy_port=18181)
            self.assertNotIn("--ephemeral", plan_c.inner_cmd)
            self.assertNotIn("--ignore-user-config", plan_c.inner_cmd)
            self.assertIn("-o", plan_c.inner_cmd)
            self.assertIn("/home/sandbox/PLAN.md", plan_c.inner_cmd)
            self.assertIn("/home/sandbox/PLAN_PROMPT.md", plan_c.sandbox_cmd)
            # Phase 1 mounts workspace read-only (--ro-bind <ws> /workspace/repo/workspace)
            ws_ro_idx = plan_c.sandbox_cmd.index(str(layout.workspace_dir))
            self.assertEqual(plan_c.sandbox_cmd[ws_ro_idx - 1], "--ro-bind")

            self.assertEqual(exec_c.inner_cmd[:4], ["codex", "exec", "resume", "--last"])
            self.assertIn("--all", exec_c.inner_cmd)
            self.assertIn("/home/sandbox/EXEC_PROMPT.md", exec_c.sandbox_cmd)
            ws_rw_idx = exec_c.sandbox_cmd.index(str(layout.workspace_dir))
            self.assertEqual(exec_c.sandbox_cmd[ws_rw_idx - 1], "--bind")

            plan_cl, exec_cl = runners.build_claude_plan_invocations(layout, llm_cfg, backend="docker", proxy_port=18182)
            self.assertIn("--permission-mode", plan_cl.inner_cmd)
            self.assertIn("plan", plan_cl.inner_cmd)
            self.assertNotIn("--dangerously-skip-permissions", plan_cl.inner_cmd)
            self.assertIn(f"{layout.workspace_dir}:{layout.container_workspace}:ro", plan_cl.sandbox_cmd)

            self.assertIn("-c", exec_cl.inner_cmd)
            self.assertIn("--dangerously-skip-permissions", exec_cl.inner_cmd)
            self.assertIn(f"{layout.workspace_dir}:{layout.container_workspace}:rw", exec_cl.sandbox_cmd)


if __name__ == "__main__":
    unittest.main()
