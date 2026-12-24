"""Offline unit tests for the Codex CLI adapter (aliases, host-login, proxy, resume)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from cfubench import (
    __main__ as cli, benchmark, codex, egress_proxy, embench,
    opencode, platform_snapshot, runs, storage,
)


class CodexAdapterTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.runs_patch = mock.patch.object(runs, "RUNS", self.base / "runs")
        self.runs_patch.start()
        self.addCleanup(self.runs_patch.stop)

    def _make_fake_elf(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x7fELF" + b"\x00" * 64)
        path.chmod(0o755)
        return path

    def _make_fake_codex_home(self, path: Path, *, with_config=False, profile=None) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        (path / "auth.json").write_text('{"tokens":{"access_token":"dummy-not-real"}}\n')
        (path / "history.jsonl").write_text('{"secret":"history"}\n')
        (path / "AGENTS.md").write_text("# personal instructions\n")
        (path / "sessions").mkdir(exist_ok=True)
        (path / "sessions" / "old.json").write_text("{}\n")
        if with_config:
            (path / "config.toml").write_text('model_provider = "custom"\n')
        if profile:
            (path / f"{profile}.config.toml").write_text('model = "gpt-5-codex"\n')
        return path

    def _make_npm_codex_tree(self) -> tuple[Path, Path]:
        pkg = self.base / "npm/@openai/codex"
        js = pkg / "bin/codex.js"
        js.parent.mkdir(parents=True)
        js.write_text("#!/usr/bin/env node\n// codex wrapper\n")
        js.chmod(0o755)
        vendor = pkg / "node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl"
        native = self._make_fake_elf(vendor / "bin/codex")
        (vendor / "codex-path").mkdir(parents=True)
        self._make_fake_elf(vendor / "codex-path/rg")
        return js, vendor

    def test_resolve_npm_native_dir(self):
        js, vendor = self._make_npm_codex_tree()
        with mock.patch.object(codex.os, "uname", return_value=SimpleNamespace(machine="x86_64")):
            spec = codex.resolve_codex_spec(str(js))
        self.assertEqual(spec.source_kind, "npm_native")
        self.assertEqual(spec.mount_dir, vendor.resolve())
        self.assertEqual(spec.executable, (vendor / "bin/codex").resolve())

    def test_resolve_wrapper_script_extracts_codex_home_model_and_args(self):
        native = self._make_fake_elf(self.base / "bin/codex-real")
        codex_home = self.base / "codex-plus"
        wrapper = self.base / "bin/codexp"
        wrapper.write_text(
            f"#!/bin/sh\n"
            f"export CODEX_HOME={codex_home}\n"
            f"exec {native} -m gpt-5.3-codex --effort high -p plus --dangerously-bypass-approvals-and-sandbox \"$@\"\n"
        )
        wrapper.chmod(0o755)
        spec = codex.resolve_codex_spec(str(wrapper))
        self.assertEqual(spec.source_kind, "wrapper")
        self.assertEqual(spec.executable, native.resolve())
        self.assertEqual(spec.alias_codex_home, codex_home)
        self.assertEqual(spec.alias_model, "gpt-5.3-codex")
        self.assertEqual(spec.alias_profile, "plus")
        self.assertEqual(spec.extra_args, ("--effort", "high"))

    def test_resolve_shell_alias_and_reject_unsafe_syntax(self):
        native = self._make_fake_elf(self.base / "bin/codex-real")
        codex_home = self.base / "codex-alias-home"
        alias_line = f"CODEX_HOME={codex_home} {native} -m codex-plan --effort medium"
        with mock.patch.object(codex.shutil, "which", return_value=None), \
             mock.patch.object(codex, "_lookup_shell_alias", return_value=alias_line):
            spec = codex.resolve_codex_spec("codexp")
        self.assertEqual(spec.source_kind, "alias")
        self.assertEqual(spec.selector, "codexp")
        self.assertEqual(spec.alias_codex_home, codex_home)
        self.assertEqual(spec.alias_model, "codex-plan")
        self.assertEqual(spec.extra_args, ("--effort", "medium"))

        with mock.patch.object(codex.shutil, "which", return_value=None), \
             mock.patch.object(codex, "_lookup_shell_alias", return_value=f"{native} | tee /tmp/x"):
            with self.assertRaisesRegex(ValueError, "unsupported shell syntax"):
                codex.resolve_codex_spec("codexp")

    def test_stage_host_login_copies_only_allowlisted_files_and_cleans_up(self):
        src_home = self._make_fake_codex_home(self.base / "src-codex", with_config=True, profile="plus")
        dest_home = self.base / "run/home"
        staged = codex.stage_host_login(dest_home, source_codex_home=src_home, profile="plus")
        codex_dir = dest_home / ".codex"
        self.assertEqual(sorted(p.name for p in codex_dir.iterdir()), ["auth.json", "plus.config.toml"])
        mode = stat.S_IMODE((codex_dir / "auth.json").stat().st_mode)
        self.assertEqual(mode, 0o600)
        self.assertFalse((codex_dir / "history.jsonl").exists())
        self.assertFalse((codex_dir / "AGENTS.md").exists())
        self.assertFalse((codex_dir / "sessions").exists())
        codex.cleanup_staged_credentials(staged)
        self.assertEqual(list(codex_dir.iterdir()), [])

    def test_build_exec_and_resume_args(self):
        first = codex.build_exec_args(
            model="gpt-5.3-codex",
            profile="plus",
            extra_args=["-C", "/ignored-later", "--effort", "high"],
            ignore_user_config=True,
            ephemeral=False,
        )
        self.assertEqual(first[:2], ["exec", "--json"])
        self.assertIn("--web-search", first)
        self.assertEqual(first[first.index("--web-search") + 1], "disabled")
        self.assertIn("--no-read-memories", first)
        self.assertIn("--ignore-user-config", first)
        self.assertEqual(first[first.index("-C") + 1], "/work")
        self.assertEqual(first[-1], "-")

        resumed = codex.build_exec_args(
            model="gpt-5.3-codex",
            profile="plus",
            extra_args=["-C", "/bad", "--no-read-memories", "--effort", "high"],
            ignore_user_config=True,
            session_id="0199a213-thread",
        )
        self.assertEqual(resumed[:3], ["exec", "resume", "0199a213-thread"])
        self.assertNotIn("-C", resumed)
        self.assertNotIn("--no-read-memories", resumed)
        self.assertIn("--effort", resumed)
        self.assertEqual(resumed[-1], "-")

    def test_docker_sandbox_mounts_native_dir_and_env(self):
        _js, vendor = self._make_npm_codex_tree()
        spec = codex.CodexSpec(
            selector="codex",
            executable=(vendor / "bin/codex").resolve(),
            mount_dir=vendor.resolve(),
            source_kind="npm_native",
        )
        sock = self.base / "llm.sock"
        sock.write_text("")
        run_root = self.base / "run"
        run_root.mkdir()
        with mock.patch.object(codex.shutil, "which", return_value="/usr/bin/docker"), \
             mock.patch.object(Path, "is_socket", return_value=True):
            argv = codex.docker_sandbox(
                run_root,
                spec,
                image="cfubench/solver:test",
                container_name="c1",
                network=False,
                llm_socket=sock,
                proxy_token="tok-123",
            )
        self.assertIn("-i", argv)
        self.assertEqual(argv[argv.index("--network") + 1], "none")
        self.assertIn(f"type=bind,source={vendor.resolve()},target={codex.CODEX_DIST_TARGET},readonly", argv)
        self.assertIn("CODEX_HOME=/home/agent/.codex", argv)
        self.assertIn("CFUBENCH_PROXY_TOKEN=tok-123", argv)
        self.assertEqual(argv[-2:], ["cfubench/solver:test", f"{codex.CODEX_DIST_TARGET}/bin/codex"])

    def test_solve_host_login_resumes_and_cleans_auth_and_tags_taint(self):
        src_home = self._make_fake_codex_home(self.base / "src-codex")
        native = self._make_fake_elf(self.base / "bin/codex")
        spec = codex.resolve_codex_spec(str(native))
        root = self.base / "runs/codex-run"
        root.mkdir(parents=True)
        (root / "work").mkdir()
        sock = self.base / "control.sock"
        sock.write_text("")
        calls = []

        def fake_run(argv, **kwargs):
            calls.append((argv, kwargs["input"].decode("utf-8")))
            self.assertTrue((root / "home/.codex/auth.json").is_file())
            if len(calls) == 1:
                kwargs["stdout"].write((
                    json.dumps({"type": "thread.started", "thread_id": "thread_123"}) + "\n"
                    + json.dumps({"type": "item.completed", "item": {"type": "command_execution"}}) + "\n"
                    + json.dumps({"type": "turn.completed", "usage": {
                        "input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 20,
                    }}) + "\n"
                ).encode())
            else:
                kwargs["stdout"].write((
                    json.dumps({"type": "item.completed", "item": {"type": "web_search"}}) + "\n"
                    + json.dumps({"type": "turn.completed", "usage": {
                        "input_tokens": 50, "cached_input_tokens": 10, "output_tokens": 15,
                    }}) + "\n"
                ).encode())
                (root / "submission.json").write_text('{"receipt":{},"sources":{}}\n')
            return SimpleNamespace(returncode=0)

        with mock.patch.object(codex, "sandbox", return_value=["fake-codex"]), \
             mock.patch.object(codex.subprocess, "run", side_effect=fake_run):
            record = codex.solve(
                root, "PROMPT BODY", spec=spec, model="gpt-5.3-codex",
                timeout=120, network=True, auth_mode="host_login",
                codex_home=src_home, control_socket=sock,
                max_continuations=2,
                check_ready=lambda: (False, "co-design requires both hardware and workload changes"),
            )

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1], "PROMPT BODY")
        self.assertIn("resume", calls[1][0])
        self.assertIn("thread_123", calls[1][0])
        self.assertIn("co-design requires both hardware and workload changes", calls[1][1])
        # Credentials MUST be removed once solve exits.
        self.assertFalse((root / "home/.codex/auth.json").exists())
        self.assertEqual(record["continuation_count"], 1)
        self.assertEqual(record["continuation_stop_reason"], "submitted")
        self.assertEqual(record["auth_mode"], "host_login")
        self.assertTrue(record["tainted"])
        self.assertEqual(record["taint_reasons"], ["open_network", "host_login", "web_tool_used"])
        self.assertEqual(record["web_tools_used"], ["web_search"])
        usage = json.loads((root / "llm_usage.json").read_text())
        self.assertEqual(usage["usage_source"], "cli_events")
        self.assertEqual(usage["usage"]["calls"], 2)
        self.assertEqual(usage["usage"]["input_tokens"], 150)
        self.assertEqual(usage["usage"]["cached_input_tokens"], 50)
        self.assertEqual(usage["usage"]["output_tokens"], 35)
        self.assertEqual(usage["usage"]["total_tokens"], 185)
        meta = runs.network_metadata(root)
        self.assertEqual(meta["auth_mode"], "host_login")
        self.assertTrue(meta["tainted"])
        self.assertIn("host_login", meta["taint_reasons"])

    def test_solve_host_login_refuses_closed_network(self):
        native = self._make_fake_elf(self.base / "bin/codex")
        spec = codex.resolve_codex_spec(str(native))
        root = self.base / "runs/closed-host"
        root.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "requires either --image"):
            codex.solve(
                root, "PROMPT", spec=spec, timeout=60, network=False,
                auth_mode="host_login",
            )

    def test_solve_proxy_mode_is_clean_and_untainted(self):
        native = self._make_fake_elf(self.base / "bin/codex")
        spec = codex.resolve_codex_spec(str(native))
        root = self.base / "runs/codex-proxy"
        root.mkdir(parents=True)
        (root / "work").mkdir()
        sock = self.base / "llm.sock"
        sock.write_text("")
        seen = {}

        def fake_run(argv, **kwargs):
            seen["cfg"] = (root / "home/.codex/config.toml").read_text()
            kwargs["stdout"].write(
                (json.dumps({"type": "thread.started", "thread_id": "tp_1"}) + "\n").encode()
            )
            return SimpleNamespace(returncode=0)

        proxy_toml = codex.proxy_config_toml(port=18080, model="locked/model", wire_api="responses")
        with mock.patch.object(codex, "docker_sandbox", return_value=["docker-run"]), \
             mock.patch.object(codex.subprocess, "run", side_effect=fake_run):
            record = codex.solve(
                root, "PROMPT", spec=spec, model="locked/model",
                timeout=60, network=False, auth_mode="proxy",
                proxy_config_text=proxy_toml, proxy_token="tok-proxy",
                image="cfubench/solver:test", llm_socket=sock,
                network_mode="proxy_only",
            )
        self.assertIn('base_url = "http://127.0.0.1:18080/v1"', seen["cfg"])
        self.assertFalse((root / "home/.codex/config.toml").exists())
        self.assertFalse(record["tainted"])
        self.assertEqual(record["taint_reasons"], [])
        self.assertEqual(record["auth_mode"], "proxy")
        self.assertEqual(record["network_mode"], "proxy_only")

    def test_proxy_config_toml_uses_responses_and_disables_web_search(self):
        text = codex.proxy_config_toml(port=18080, model="locked/model", wire_api="auto")
        self.assertIn('model = "locked/model"', text)
        self.assertIn('web_search = "disabled"', text)
        self.assertIn('base_url = "http://127.0.0.1:18080/v1"', text)
        self.assertIn('env_key = "CFUBENCH_PROXY_TOKEN"', text)
        self.assertIn('wire_api = "responses"', text)

    def test_event_tail_parses_codex_events(self):
        events_path = self.base / "events.jsonl"
        events_path.write_text(
            json.dumps({"type": "thread.started", "thread_id": "t1"}) + "\n"
            + json.dumps({"type": "turn.started"}) + "\n"
            + json.dumps({"type": "item.completed", "item": {"type": "command_execution"}}) + "\n"
            + json.dumps({"type": "turn.completed", "usage": {
                "input_tokens": 12, "cached_input_tokens": 4, "output_tokens": 8,
            }}) + "\n"
        )
        tail = benchmark.EventTail(events_path)
        tail.poll()
        self.assertEqual(tail.steps, 1)
        self.assertEqual(tail.steps_finished, 1)
        self.assertEqual(tail.tool_calls, 1)
        self.assertEqual(tail.last_tool, "shell")
        self.assertEqual(tail.tokens["input"], 12)
        self.assertEqual(tail.tokens["cache_read"], 4)
        self.assertEqual(tail.tokens["output"], 8)
        self.assertEqual(tail.phase(), "waiting model")

    def test_event_tail_counts_codex_steps_within_turn(self):
        events_path = self.base / "events.jsonl"
        events_path.write_text(
            json.dumps({"type": "thread.started", "thread_id": "t1"}) + "\n"
            + json.dumps({"type": "turn.started"}) + "\n"
            + json.dumps({"type": "item.completed", "item": {
                "id": "item_0", "type": "agent_message", "phase": "commentary",
                "text": "Inspecting the workspace.",
            }}) + "\n"
            + json.dumps({"type": "item.started", "item": {
                "id": "item_1", "type": "tool_call", "tool": "exec",
            }}) + "\n"
            + json.dumps({"type": "item.started", "item": {
                "id": "item_2", "type": "command_execution", "command": "ls",
            }}) + "\n"
            + json.dumps({"type": "item.completed", "item": {
                "id": "item_2", "type": "command_execution", "command": "ls",
                "status": "completed",
            }}) + "\n"
            + json.dumps({"type": "item.completed", "item": {
                "id": "item_1", "type": "tool_call", "tool": "exec",
            }}) + "\n"
            + json.dumps({"type": "item.started", "item": {
                "id": "item_3", "type": "tool_call", "tool": "exec",
            }}) + "\n"
            + json.dumps({"type": "item.started", "item": {
                "id": "item_4", "type": "command_execution", "command": "make",
            }}) + "\n"
            + json.dumps({"type": "item.completed", "item": {
                "id": "item_4", "type": "command_execution", "command": "make",
                "status": "completed",
            }}) + "\n"
            + json.dumps({"type": "item.completed", "item": {
                "id": "item_3", "type": "tool_call", "tool": "exec",
            }}) + "\n"
            + json.dumps({"type": "item.completed", "item": {
                "id": "item_5", "type": "agent_message", "phase": "final_answer",
                "text": "Done.",
            }}) + "\n"
            + json.dumps({"type": "turn.completed", "usage": {
                "input_tokens": 10, "cached_input_tokens": 2, "output_tokens": 4,
            }}) + "\n"
        )
        tail = benchmark.EventTail(events_path)
        tail.poll()
        self.assertEqual(tail.steps, 3)
        self.assertEqual(tail.steps_finished, 3)
        self.assertEqual(tail.tool_calls, 2)
        self.assertEqual(tail.last_tool, "shell")

    def test_budget_config_args_enable_native_budget_and_hooks(self):
        budget_args = codex.budget_config_args(
            rollout_budget_tokens=20000000, model_hook=True
        )
        self.assertTrue(any(
            arg.startswith("features.rollout_budget=")
            and "limit_tokens=20000000" in arg
            and "reminder_at_remaining_tokens=[]" in arg
            for arg in budget_args
        ))
        self.assertIn("--dangerously-bypass-hook-trust", budget_args)
        self.assertTrue(any("hooks.PreModelRequest=" in arg for arg in budget_args))
        self.assertTrue(any("hooks.PostModelRequest=" in arg for arg in budget_args))
        self.assertTrue(any("hooks.PostToolUse=" in arg for arg in budget_args))
        argv = codex.build_exec_args(
            model="m", extra_args=["--effort", "low"], budget_args=budget_args
        )
        self.assertIn("--effort", argv)
        self.assertTrue(any("features.rollout_budget=" in arg for arg in argv))
        resumed = codex.build_exec_args(
            model="m", budget_args=budget_args, session_id="thread_1"
        )
        self.assertIn("resume", resumed)
        self.assertIn("--dangerously-bypass-hook-trust", resumed)

    def test_budget_hook_injects_post_tool_reminders_once_per_tier(self):
        home = self.base / "hook-home"
        log = codex.install_budget_hook(
            home, max_llm_calls=0, max_total_tokens=100,
            timeout_s=0.0, start_epoch=time.time(),
        )
        script = home / ".codex/cfubench_model_hook.py"

        def post_tool():
            result = subprocess.run(
                [sys.executable, str(script)],
                input=json.dumps({"hook_event_name": "PostToolUse"}),
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout

        def add_tokens(total):
            with log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({
                    "kind": "post", "status": "completed",
                    "token_usage": {"total_tokens": total},
                }) + "\n")

        add_tokens(20)
        self.assertEqual(post_tool().strip(), "")
        add_tokens(10)
        first = post_tool()
        payload = json.loads(first)
        self.assertEqual(
            payload["hookSpecificOutput"]["hookEventName"], "PostToolUse"
        )
        self.assertIn("[cfubench host budget reminder]", payload["hookSpecificOutput"]["additionalContext"])
        self.assertIn("25% consumed milestone", payload["hookSpecificOutput"]["additionalContext"])
        self.assertEqual(post_tool().strip(), "")
        add_tokens(30)
        second = json.loads(post_tool())
        self.assertIn("50% consumed milestone", second["hookSpecificOutput"]["additionalContext"])

        timed_home = self.base / "hook-time"
        codex.install_budget_hook(
            timed_home, max_llm_calls=0, max_total_tokens=0,
            timeout_s=100.0, start_epoch=time.time() - 80.0,
        )
        timed_script = timed_home / ".codex/cfubench_model_hook.py"
        timed = subprocess.run(
            [sys.executable, str(timed_script)],
            input=json.dumps({"hook_event_name": "PostToolUse"}),
            text=True, capture_output=True, check=False,
        )
        self.assertEqual(timed.returncode, 0, timed.stderr)
        self.assertIn(
            "75% consumed milestone",
            json.loads(timed.stdout)["hookSpecificOutput"]["additionalContext"],
        )

    def test_summarize_usage_reads_model_request_hook_log(self):
        log = self.base / "model_requests.jsonl"
        log.write_text(
            json.dumps({"kind": "post", "status": "completed", "token_usage": {
                "input_tokens": 100, "cached_input_tokens": 40,
                "output_tokens": 20, "total_tokens": 120,
            }}) + "\n"
            + json.dumps({"kind": "post", "status": "failed", "token_usage": {
                "input_tokens": 50, "cached_input_tokens": 10,
                "output_tokens": 15,
            }}) + "\n"
            + json.dumps({"kind": "blocked", "reason": "max_total_tokens reached (185/100)"})
            + "\n"
        )
        usage = codex.summarize_usage(self.base / "events.jsonl", log)
        self.assertEqual(usage["calls"], 2)
        self.assertEqual(usage["input_tokens"], 150)
        self.assertEqual(usage["cached_input_tokens"], 50)
        self.assertEqual(usage["output_tokens"], 35)
        self.assertEqual(usage["total_tokens"], 185)
        self.assertEqual(usage["errors"], 1)
        self.assertTrue(usage["budget_exhausted"])
        self.assertEqual(usage["exhausted_reason"], "max_total_tokens reached (185/100)")

    def test_solve_host_login_budget_hook_blocks_and_reports_budget(self):
        src_home = self._make_fake_codex_home(self.base / "src-codex")
        native = self._make_fake_elf(self.base / "bin/codex")
        spec = codex.resolve_codex_spec(str(native))
        root = self.base / "runs/codex-budget"
        root.mkdir(parents=True)
        (root / "work").mkdir()
        captured = {}

        class FakeStdin:
            def write(self, data):
                captured["prompt"] = data

            def close(self):
                pass

        class FakeProc:
            pid = os.getpid()

            def __init__(self, argv, **kwargs):
                captured["argv"] = argv
                self.returncode = None
                self.stdin = FakeStdin()
                log = root / "home/.codex/cfubench_model_requests.jsonl"
                log.write_text(
                    json.dumps({"kind": "post", "status": "completed", "token_usage": {
                        "input_tokens": 100, "cached_input_tokens": 40,
                        "output_tokens": 50, "total_tokens": 150,
                    }}) + "\n"
                    + json.dumps({
                        "kind": "blocked",
                        "reason": "max_llm_calls reached (1/1)",
                    }) + "\n"
                )

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = -15

            def kill(self):
                self.returncode = -9

            def wait(self, timeout=None):
                self.returncode = -15
                return self.returncode

        with mock.patch.object(codex, "sandbox", return_value=["fake-codex"]), \
             mock.patch.object(codex.subprocess, "Popen",
                               side_effect=lambda argv, **kw: FakeProc(argv, **kw)), \
             mock.patch.object(codex.os, "killpg"):
            with self.assertRaisesRegex(ValueError, "Codex agent_error"):
                codex.solve(
                    root, "PROMPT", spec=spec, model="gpt-5.3-codex",
                    timeout=120, network=True, auth_mode="host_login",
                    codex_home=src_home, max_continuations=2,
                    max_llm_calls=1, max_total_tokens=200,
                )

        argv = captured["argv"]
        self.assertTrue(any("features.rollout_budget=" in arg and "limit_tokens=200" in arg
                            for arg in argv))
        self.assertIn("--dangerously-bypass-hook-trust", argv)
        self.assertTrue(any("hooks.PreModelRequest=" in arg for arg in argv))
        script = (root / "home/.codex/cfubench_model_hook.py").read_text()
        self.assertIn("MAX_CALLS = 1", script)
        self.assertIn("MAX_TOKENS = 200", script)
        self.assertIn("TIMEOUT_S =", script)
        self.assertIn("START_EPOCH =", script)
        usage = json.loads((root / "llm_usage.json").read_text())
        self.assertEqual(usage["usage_source"], "model_request_hook")
        self.assertEqual(usage["budget"], {"max_llm_calls": 1, "max_total_tokens": 200})
        self.assertEqual(usage["usage"]["calls"], 1)
        self.assertEqual(usage["usage"]["total_tokens"], 150)
        self.assertTrue(usage["usage"]["budget_exhausted"])
        self.assertEqual(usage["usage"]["exhausted_reason"], "max_llm_calls reached (1/1)")

    def test_benchmark_forwards_codex_flags_and_validates_alias_auth(self):
        src_home = self._make_fake_codex_home(self.base / "codex-home")
        native = self._make_fake_elf(self.base / "bin/codex")
        args = cli.parser().parse_args([
            "benchmark", "--preset", "mini", "--agent", "codex",
            "--codex-bin", str(native), "--codex-home", str(src_home),
            "--codex-profile", "plus", "--codex-copy-config",
            "--codex-args", "--effort high", "--allow-network", "--no-progress",
        ])
        model = benchmark._validate_common_args(args, ["crc32"])
        self.assertEqual(model, "default")
        cmd = benchmark.build_child_command(args, benchmark.JobSpec(0, "crc32", 1, "r1"), "sha256:img")
        for expected in (
            "--agent", "codex", "--codex-bin", str(native),
            "--codex-home", str(src_home.resolve()), "--codex-profile", "plus",
            "--codex-copy-config", "--codex-args", "--effort high", "--allow-network",
        ):
            self.assertIn(expected, cmd)

        bad_plan = cli.parser().parse_args([
            "benchmark", "--agent", "codex", "--codex-bin", str(native),
            "--allow-network", "--plan-first",
        ])
        with self.assertRaisesRegex(ValueError, "plan-first"):
            benchmark._validate_common_args(bad_plan, ["crc32"])

        bad_closed = cli.parser().parse_args([
            "benchmark", "--agent", "codex", "--codex-bin", str(native),
            "--codex-home", str(src_home), "--egress-allow", "custom.openai.com",
            "--no-progress",
        ])
        self.assertEqual(benchmark._validate_common_args(bad_closed, ["crc32"]), "default")
        closed_cmd = benchmark.build_child_command(
            bad_closed, benchmark.JobSpec(0, "crc32", 1, "r2"), "sha256:img"
        )
        self.assertIn("--egress-allow", closed_cmd)
        self.assertIn("custom.openai.com", closed_cmd)
        self.assertNotIn("--allow-network", closed_cmd)

        bad_bwrap_closed = cli.parser().parse_args([
            "run", "--task", "crc32", "--agent", "codex",
            "--codex-bin", str(native), "--codex-home", str(src_home),
        ])
        with self.assertRaisesRegex(ValueError, "requires --image"):
            cli.dispatch(bad_bwrap_closed)

    def test_resolve_alias_strips_gcp_and_graftcp_wrappers(self):
        native = self._make_fake_elf(self.base / "bin/codex-real")
        codex_home = self.base / "codex-gcp-home"
        alias_line = f"gcp CODEX_HOME={codex_home} {native} -m gpt-5.3-codex"
        with mock.patch.object(codex.shutil, "which", return_value=None), \
             mock.patch.object(codex, "_lookup_shell_alias", return_value=alias_line):
            spec = codex.resolve_codex_spec("codexp")
        self.assertEqual(spec.source_kind, "alias")
        self.assertEqual(spec.host_wrappers, ("gcp",))
        self.assertEqual(spec.alias_codex_home, codex_home)
        self.assertEqual(spec.alias_model, "gpt-5.3-codex")
        self.assertEqual(spec.executable, native.resolve())

        with mock.patch.object(codex.shutil, "which", return_value=None), \
             mock.patch.object(codex, "_lookup_shell_alias", return_value=f"graftcp -f x.conf {native}"):
            with self.assertRaisesRegex(ValueError, "flags to host proxy wrapper"):
                codex.resolve_codex_spec("codexp")

    def test_solve_host_login_egress_allowlist_uses_network_none_and_proxy_env(self):
        src_home = self._make_fake_codex_home(self.base / "src-codex")
        native = self._make_fake_elf(self.base / "bin/codex")
        spec = codex.resolve_codex_spec(str(native))
        root = self.base / "runs/codex-egress"
        root.mkdir(parents=True)
        (root / "work").mkdir()
        sock = self.base / "egress.sock"
        sock.write_text("")
        seen_docker = {}

        def fake_run(argv, **kwargs):
            kwargs["stdout"].write(
                (json.dumps({"type": "thread.started", "thread_id": "te_1"}) + "\n").encode()
            )
            return SimpleNamespace(returncode=0)

        with mock.patch.object(codex.shutil, "which", return_value="/usr/bin/docker"), \
             mock.patch.object(Path, "is_socket", return_value=True), \
             mock.patch.object(codex.subprocess, "run", side_effect=fake_run) as run_mock:
            record = codex.solve(
                root, "PROMPT", spec=spec, model="gpt-5.3-codex",
                timeout=60, network=False, auth_mode="host_login",
                codex_home=src_home, image="cfubench/solver:test",
                llm_socket=sock, egress_proxy_url="http://127.0.0.1:18080",
                network_mode="egress_allowlist",
            )
            seen_docker["argv"] = run_mock.call_args.args[0]
        argv = seen_docker["argv"]
        self.assertEqual(argv[argv.index("--network") + 1], "none")
        self.assertIn("HTTPS_PROXY=http://127.0.0.1:18080", argv)
        self.assertIn("HTTP_PROXY=http://127.0.0.1:18080", argv)
        self.assertIn("NO_PROXY=127.0.0.1,localhost", argv)
        self.assertFalse((root / "home/.codex/auth.json").exists())
        self.assertEqual(record["network_mode"], "egress_allowlist")
        self.assertEqual(record["auth_mode"], "host_login")
        self.assertEqual(record["taint_reasons"], ["host_login"])
        self.assertTrue(record["tainted"])

    def test_egress_proxy_allows_whitelisted_host_and_blocks_others(self):
        sock_path = self.base / "egress-test.sock"
        connected = []

        def fake_connector(addr, timeout):
            connected.append(addr)
            a, b = socket.socketpair()
            def echo():
                try:
                    data = b.recv(4096)
                    if data:
                        b.sendall(b"ECHO:" + data)
                finally:
                    b.close()
            threading.Thread(target=echo, daemon=True).start()
            return a

        proxy = egress_proxy.EgressProxy(
            listen_sock=sock_path,
            allowed_hosts=("chatgpt.com", "*.allowed.test"),
            connector=fake_connector,
        )
        with proxy:
            # 1) Allowed host + pipelined payload after headers.
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(5)
                client.connect(str(sock_path))
                client.sendall(
                    b"CONNECT chatgpt.com:443 HTTP/1.1\r\n"
                    b"Host: chatgpt.com:443\r\n\r\nHELLO"
                )
                resp = b""
                while b"\r\n\r\n" not in resp:
                    resp += client.recv(4096)
                self.assertTrue(resp.startswith(b"HTTP/1.1 200 Connection Established"))
                tail = resp.split(b"\r\n\r\n", 1)[1]
                while b"ECHO:HELLO" not in tail:
                    chunk = client.recv(4096)
                    if not chunk:
                        break
                    tail += chunk
                self.assertIn(b"ECHO:HELLO", tail)

            # 2) Blocked host (github.com) must return 403 without calling connector.
            for target, expected in (
                (b"CONNECT github.com:443 HTTP/1.1\r\n\r\n", b"403 Forbidden"),
                (b"CONNECT 1.2.3.4:443 HTTP/1.1\r\n\r\n", b"403 Forbidden"),
                (b"CONNECT chatgpt.com:8443 HTTP/1.1\r\n\r\n", b"403 Forbidden"),
                (b"GET http://chatgpt.com/ HTTP/1.1\r\n\r\n", b"405 Method Not Allowed"),
            ):
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.settimeout(5)
                    client.connect(str(sock_path))
                    client.sendall(target)
                    reply = client.recv(4096)
                    self.assertIn(expected, reply)
        self.assertEqual(connected, [("chatgpt.com", 443)])
        self.assertFalse(sock_path.exists())
        audit = proxy.snapshot_audit()
        self.assertEqual(audit["allowed"], {"chatgpt.com:443": 1})
        self.assertEqual(audit["blocked"]["github.com:443"], 1)
        self.assertEqual(audit["blocked"]["1.2.3.4:443"], 1)
        self.assertEqual(audit["blocked"]["chatgpt.com:8443"], 1)

        self.assertTrue(egress_proxy.host_allowed("sub.allowed.test", ("*.allowed.test",)))
        self.assertFalse(egress_proxy.host_allowed("evilallowed.test", ("*.allowed.test",)))
        for bad in ("https://chatgpt.com", "127.0.0.1", "*"):
            with self.assertRaises(ValueError):
                egress_proxy.normalize_host_pattern(bad)

    def test_storage_clean_heavy_removes_codex_proxy_config(self):
        root = self.base / "clean-me"
        root.mkdir()
        (root / "codex-proxy.toml").write_text("x\n")
        (root / "opencode-proxy.json").write_text("{}\n")
        (root / "home").mkdir()
        (root / "scratch").mkdir()
        storage.clean_heavy(root)
        self.assertFalse((root / "codex-proxy.toml").exists())
        self.assertFalse((root / "opencode-proxy.json").exists())
        self.assertFalse((root / "home").exists())
        self.assertFalse((root / "scratch").exists())


if __name__ == "__main__":
    unittest.main()
