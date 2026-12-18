"""Offline tests for original-style API-key configs and the local model proxy."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from cfubench import __main__ as cli, llm_config, llm_proxy, platform_snapshot, runs


class FakeUpstream(BaseHTTPRequestHandler):
    requests = []

    def log_message(self, *_args):
        return

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        self.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
        data = {
            "id": "fake", "object": "chat.completion", "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
        }
        raw = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class LlmConfigAndProxyTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        FakeUpstream.requests = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.config = self.base / "local.json"
        self.config.write_text(json.dumps({
            "name": "local", "model": "locked/target",
            "base_url": f"http://127.0.0.1:{self.server.server_port}/v1?token=hidden",
            "api_key": "sk-upstream-secret", "api_mode": "chat",
            "temperature": 0.25, "output_reserve_tokens": 256, "thinking": False,
        }))
        patch = mock.patch.object(runs, "RUNS", self.base / "runs")
        patch.start()
        self.addCleanup(patch.stop)

    def test_config_uses_original_fields_without_logging_secrets(self):
        cfg = llm_config.load_config(self.base, str(self.config))
        self.assertEqual((cfg["model"], cfg["api_key"]), ("locked/target", "sk-upstream-secret"))
        described = llm_config.describe(cfg, str(self.config))
        self.assertNotIn("sk-upstream-secret", json.dumps(described))
        self.assertNotIn("hidden", described["endpoint"])
        self.assertTrue(described["api_key_configured"])
        self.assertEqual(described["config"], "local")

        env_cfg = self.base / "env.json"
        env_cfg.write_text(json.dumps({
            "model": "env-model", "base_url": "https://gateway.invalid/v1",
            "api_key_env": "CFUBENCH_TEST_KEY",
        }))
        with mock.patch.dict(os.environ, CFUBENCH_TEST_KEY="sk-env-secret"):
            cfg = llm_config.load_config(self.base, str(env_cfg))
        self.assertEqual(cfg["api_key"], "sk-env-secret")
        with mock.patch.dict(os.environ, OPENAI_API_KEY="sk-default-env",
                             OPENAI_BASE_URL="https://default.invalid/v1",
                             CFU_AGENT_MODEL="default-model"):
            cfg = llm_config.load_config(self.base, "default")
        self.assertEqual(cfg["api_key"], "sk-default-env")
        for bad in ("../secret", "/no/such/json", ""):
            with self.subTest(selector=bad), self.assertRaises(ValueError):
                llm_config.load_config(self.base, bad)

    def test_proxy_locks_model_injects_key_and_requires_local_token(self):
        cfg = llm_config.load_config(self.base, str(self.config))
        proxy = llm_proxy.LlmProxy(
            llm_cfg=cfg, budget=llm_proxy.BudgetPolicy(max_llm_calls=2),
            listen_tcp=("127.0.0.1", 0), client_token="local-token")
        with proxy:
            port = proxy.bound_address[1]

            def post(token, payload):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                headers = {"Content-Type": "application/json"}
                if token is not None:
                    headers["Authorization"] = "Bearer " + token
                conn.request("POST", "/v1/chat/completions",
                             body=json.dumps(payload), headers=headers)
                response = conn.getresponse()
                body = response.read()
                conn.close()
                return response.status, body

            status, body = post("local-token", {
                "model": "sneaky/model", "messages": [{"role": "user", "content": "hi"}],
            })
            self.assertEqual(status, 200)
            result = json.loads(body)
            self.assertEqual(result["choices"][0]["message"]["content"], "OK")
            request = FakeUpstream.requests[0]
            self.assertEqual(request["body"]["model"], "locked/target")
            self.assertEqual(request["body"]["temperature"], 0.25)
            self.assertEqual(request["body"]["max_completion_tokens"], 256)
            self.assertEqual(request["headers"]["Authorization"], "Bearer sk-upstream-secret")
            self.assertNotIn(b"sk-upstream-secret", body)
            self.assertEqual(post("wrong-token", {"model": "x", "messages": []})[0], 401)
            self.assertEqual(len(FakeUpstream.requests), 1)
            self.assertEqual(post("local-token", {"model": "x", "messages": []})[0], 200)
            self.assertEqual(post("local-token", {"model": "x", "messages": []})[0], 429)
            usage = proxy.snapshot_usage()
            self.assertEqual((usage.calls, usage.total_tokens), (2, 28))
            self.assertTrue(usage.budget_exhausted)

    def test_opencode_config_denies_web_tools(self):
        config = llm_config.opencode_config(port=18080, model="m", token="t")
        self.assertEqual(config["permission"], {"webfetch": "deny", "websearch": "deny"})

    def test_opencode_proxy_wiring_never_mounts_upstream_secret(self):
        if not shutil.which("bwrap"):
            self.skipTest("requires Linux bubblewrap")
        binary = self.base / "fake-opencode"
        binary.write_text('''#!/bin/sh
set -eu
test "$1" = run && test "$2" = --standalone || exit 11
test "$PWD" = /work
test -f /config/opencode.json
! grep -q 'sk-upstream-secret' /config/opencode.json
test ! -e /work/../local.json
/usr/bin/python3 - <<'PY'
import json, urllib.request
opts = json.load(open('/config/opencode.json'))['provider']['cfubench']['options']
req = urllib.request.Request(
    opts['baseURL'] + '/chat/completions',
    data=json.dumps({'model': 'sneaky', 'messages': [{'role': 'user', 'content': 'hi'}]}).encode(),
    headers={'Authorization': 'Bearer ' + opts['apiKey'], 'Content-Type': 'application/json'})
with urllib.request.urlopen(req, timeout=10) as response:
    assert json.loads(response.read())['choices'][0]['message']['content'] == 'OK'
PY
echo '// edit' >> design/AgentCfuVerilog.v
echo '// edit' >> src/crc_32.c
echo '{"type":"finish"}'
''')
        binary.chmod(0o700)
        args = cli.parser().parse_args([
            "run", "--task", "crc32", "--run-id", "llm-wired", "--hw-lang", "verilog",
            "--llm-config", str(self.config), "--allow-network", "--opencode-bin", str(binary),
        ])
        platform = self.base / "platform"
        platform.mkdir()
        with mock.patch.object(platform_snapshot, "ensure_snapshot",
                               return_value=SimpleNamespace(digest="sha256:fixture", root=platform)), \
             mock.patch.dict(os.environ, FAKE_PRIVATE_TOKEN="forbidden"):
            result = cli.dispatch(args)
        self.assertEqual(result["status"], "sealed")
        root = runs.run_dir("llm-wired")
        self.assertEqual(len(FakeUpstream.requests), 1)
        self.assertEqual(FakeUpstream.requests[0]["headers"]["Authorization"],
                         "Bearer sk-upstream-secret")
        for name in ("recipe.json", "task.json", "llm_usage.json"):
            self.assertNotIn("sk-upstream-secret", (root / name).read_text())
        usage = json.loads((root / "llm_usage.json").read_text())
        self.assertEqual(usage["usage"]["calls"], 1)
        self.assertEqual(usage["config"]["model"], "locked/target")

    def test_llm_config_closed_mode_requires_image_and_does_not_create_run(self):
        with mock.patch.object(cli, "opencode", mock.Mock()) as agent:
            args = cli.parser().parse_args([
                "run", "--task", "crc32", "--run-id", "needs-net",
                "--llm-config", str(self.config),
            ])
            with self.assertRaisesRegex(ValueError, "requires --image"):
                cli.dispatch(args)
            agent.solve.assert_not_called()
        self.assertFalse(runs.run_dir("needs-net").exists())

    def test_cli_default_solver_and_grading_budgets(self):
        run_args = cli.parser().parse_args(
            ["run", "--task", "crc32", "--model", "local/fake"]
        )
        self.assertEqual(run_args.timeout, 3600)
        self.assertEqual(run_args.max_llm_calls, 500)
        self.assertEqual(run_args.max_total_tokens, 20_000_000)
        rng_args = cli.parser().parse_args(
            ["run-and-grade", "--task", "crc32", "--model", "local/fake", "--image", "img"]
        )
        self.assertEqual(rng_args.grade_timeout, 1800)
        bench_args = cli.parser().parse_args(["benchmark", "--preset", "mini"])
        self.assertEqual(
            (bench_args.timeout, bench_args.grade_timeout,
             bench_args.max_llm_calls, bench_args.max_total_tokens),
            (3600, 1800, 500, 20_000_000),
        )
        repair_args = cli.parser().parse_args(
            ["repair", "--task", "crc32", "--model", "local/fake", "--image", "img"]
        )
        self.assertEqual(
            (repair_args.timeout, repair_args.grade_timeout,
             repair_args.max_llm_calls, repair_args.max_total_tokens),
            (3600, 1800, 500, 20_000_000),
        )

    def test_run_with_proxy_reports_budget_exhaustion_clearly(self):
        class FakeProxy:
            bound_address = ("127.0.0.1", 0)

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def snapshot_usage(self):
                return llm_proxy.UsageTotals(
                    budget_exhausted=True,
                    exhausted_reason="max_total_tokens reached (1/0)",
                )

        root = self.base / "budget-run"
        root.mkdir()
        args = SimpleNamespace(
            max_llm_calls=0, max_total_tokens=0, opencode_bin="opencode",
            timeout=1, allow_network=False, llm_config="local",
            plan_first=True, image="cfubench/solver:test",
        )
        cfg = {"name": "local", "model": "locked/target", "api_key": "secret",
               "base_url": "https://upstream.invalid/v1", "api_mode": "chat"}
        with mock.patch.object(cli.llm_proxy, "LlmProxy", return_value=FakeProxy()), \
             mock.patch.object(cli.opencode, "solve", side_effect=ValueError("agent_error")) as solve, \
             mock.patch.object(cli.runs, "publish") as publish:
            with self.assertRaisesRegex(RuntimeError, "LLM budget exhausted: max_total_tokens"):
                cli.run_with_proxy(root, "instruction", args, cfg,
                                   image="cfubench/solver:test")
        self.assertTrue(solve.call_args.kwargs["plan_first"])
        self.assertEqual(solve.call_args.kwargs["network_mode"], "proxy_only")
        self.assertIsNotNone(solve.call_args.kwargs["llm_socket"])
        publish.assert_called_once()

    def test_proxy_injects_budget_reminders_at_quarter_milestones(self):
        cfg = llm_config.load_config(self.base, str(self.config))
        proxy = llm_proxy.LlmProxy(
            llm_cfg=cfg, budget=llm_proxy.BudgetPolicy(max_total_tokens=100),
            listen_tcp=("127.0.0.1", 0), client_token="local-token",
        )
        with proxy:
            port = proxy.bound_address[1]

            def post():
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(
                    "POST", "/v1/chat/completions",
                    body=json.dumps({"model": "x", "messages": [{"role": "user", "content": "hi"}]}),
                    headers={"Content-Type": "application/json",
                             "Authorization": "Bearer local-token"},
                )
                response = conn.getresponse()
                response.read()
                conn.close()
                return response.status

            for _ in range(4):
                self.assertEqual(post(), 200)
            self.assertEqual(len(FakeUpstream.requests), 4)
            self.assertNotIn("host budget reminder",
                             FakeUpstream.requests[-1]["body"]["messages"][-1]["content"])
            self.assertEqual(post(), 200)
            self.assertIn("50% consumed milestone",
                          FakeUpstream.requests[-1]["body"]["messages"][0]["content"])
            self.assertEqual(post(), 200)
            self.assertIn("50% consumed milestone",
                          FakeUpstream.requests[-1]["body"]["messages"][0]["content"])
            self.assertEqual(post(), 200)
            self.assertIn("75% consumed milestone",
                          FakeUpstream.requests[-1]["body"]["messages"][0]["content"])
            self.assertEqual(post(), 200)
            self.assertIn("90% consumed milestone",
                          FakeUpstream.requests[-1]["body"]["messages"][0]["content"])
            self.assertEqual(post(), 429)

    def test_budget_notice_tracks_time_calls_and_freezes_text_per_tier(self):
        now = [0.0]
        proxy = llm_proxy.LlmProxy(
            llm_cfg={"model": "locked/target"},
            budget=llm_proxy.BudgetPolicy(
                max_llm_calls=4,
                timeout_s=100.0,
                start_monotonic=0.0,
                deadline_monotonic=100.0,
            ),
            clock=lambda: now[0],
        )
        self.assertIsNone(proxy._budget_notice())
        now[0] = 25.0
        first = proxy._budget_notice()
        self.assertIn("25% consumed milestone", first)
        now[0] = 49.0
        self.assertEqual(proxy._budget_notice(), first)
        # Calls reaching 50% advances to the next tier even before time reaches 50%.
        proxy._totals.calls = 2
        half = proxy._budget_notice()
        self.assertIn("50% consumed milestone", half)
        now[0] = 50.0
        self.assertEqual(proxy._budget_notice(), half)
        now[0] = 75.0
        later = proxy._budget_notice()
        self.assertIn("75% consumed milestone", later)
        now[0] = 120.0
        self.assertIn("90% consumed milestone", proxy._budget_notice())
        # A missed wall-clock deadline is enforced by opencode.solve, not as a token-budget error.
        self.assertEqual(proxy._check_budget_precall(), "")
        self.assertFalse(proxy.snapshot_usage().budget_exhausted)

    def test_budget_instruction_states_static_limits(self):
        text = llm_proxy.format_budget_instruction(
            timeout_s=3600, max_llm_calls=500, max_total_tokens=20000000,
            track_max_llm_calls=300, track_max_total_tokens=10000000,
        )
        self.assertIn("3600 s", text)
        self.assertIn("LLM call budget: 500", text)
        self.assertIn("Total token budget: 20000000", text)
        self.assertIn("Track-wide LLM budget: calls=300, tokens=10000000", text)
        self.assertEqual(llm_proxy.format_budget_instruction(timeout_s=None), "")

    def test_budget_notice_injection_handles_responses_and_anthropic_payloads(self):
        cfg = llm_config.load_config(self.base, str(self.config))
        proxy = llm_proxy.LlmProxy(
            llm_cfg=cfg, budget=llm_proxy.BudgetPolicy(max_total_tokens=100),
            listen_tcp=("127.0.0.1", 0), client_token="local-token",
        )
        proxy._totals.total_tokens = 60
        anthropic = proxy._inject_budget_notice(
            {"messages": [{"role": "user", "content": "hi"}]}, "anthropic"
        )
        self.assertEqual(len(anthropic["messages"]), 1)
        self.assertIn("host budget reminder", anthropic["system"])
        responses = proxy._inject_budget_notice({"input": "hi"}, "responses")
        self.assertIn("host budget reminder", responses["instructions"])
        chat = proxy._inject_budget_notice(
            {"messages": [
                {"role": "system", "content": "base system"},
                {"role": "user", "content": "hi"},
            ]}, "chat"
        )
        self.assertEqual(len(chat["messages"]), 2)
        self.assertIn("base system", chat["messages"][0]["content"])
        self.assertIn("host budget reminder", chat["messages"][0]["content"])
        self.assertEqual(
            proxy._inject_budget_notice({"messages": []}, "chat"), {"messages": []}
        )
