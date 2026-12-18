"""Offline tests for closed-track network isolation and tool taint tracking."""

import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from cfubench import llm_config, opencode, runs


class ClosedNetworkTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="cfu-net-")
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        (self.base / "run").mkdir()
        self.binary = self.base / "opencode"
        self.binary.write_text("#!/bin/sh\n")
        self.binary.chmod(0o700)
        patch = mock.patch.object(runs, "RUNS", self.base / "runs")
        patch.start()
        self.addCleanup(patch.stop)

    def test_proxy_config_denies_web_tools(self):
        cfg = llm_config.opencode_config(port=18080, model="m", token="t")
        self.assertEqual(cfg["permission"]["webfetch"], "deny")
        self.assertEqual(cfg["permission"]["websearch"], "deny")

    def test_docker_sandbox_mounts_proxy_socket_without_network(self):
        sock_path = self.base / "p.sock"
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(sock_path))
        self.addCleanup(server.close)
        argv = opencode.docker_sandbox(
            self.base / "run", str(self.binary), image="img", container_name="c",
            network=False, llm_socket=sock_path,
        )
        self.assertEqual(argv[argv.index("--network") + 1], "none")
        self.assertIn(
            f"type=bind,source={sock_path.resolve()},target=/run/cfubench/llm.sock",
            argv,
        )
        self.assertEqual(argv[-2:], ["img", "/opt/opencode"])

    def test_llm_relay_streams_between_loopback_and_uds(self):
        uds_path = self.base / "p.sock"
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(uds_path))
        server.listen(4)
        self.addCleanup(server.close)
        received = []

        def serve_one():
            conn, _ = server.accept()
            try:
                data = conn.recv(4096)
                received.append(data)
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK")
            finally:
                conn.close()

        import threading
        thread = threading.Thread(target=serve_one, daemon=True)
        thread.start()
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        relay = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve().parents[2]
                                 / "cfubench/client/llm-relay"),
             "--listen", f"127.0.0.1:{port}", "--socket", str(uds_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        def stop_relay():
            relay.kill()
            relay.wait(timeout=5)
        self.addCleanup(stop_relay)
        deadline = time.time() + 5
        while True:
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                conn.request("GET", "/healthz")
                response = conn.getresponse()
                self.assertEqual((response.status, response.read()), (200, b"OK"))
                conn.close()
                break
            except OSError:
                if time.time() > deadline:
                    self.fail("llm-relay did not become ready")
                time.sleep(0.05)
        thread.join(timeout=2)
        self.assertTrue(received and b"GET /healthz" in received[0])

    def test_solve_records_web_tool_taint(self):
        root = runs.run_dir("taint-run")
        root.mkdir(parents=True)
        fake_events = (
            '{"type":"tool_use","sessionID":"ses_test","part":{"tool":"websearch"}}\n'
            '{"type":"tool_use","sessionID":"ses_test","part":{"tool":"webfetch"}}\n'
        )

        def fake_run(argv, **kwargs):
            kwargs["stdout"].write(fake_events.encode())
            kwargs["stdout"].flush()
            return SimpleNamespace(returncode=0)

        with mock.patch.object(opencode.shutil, "which",
                               side_effect=lambda name: ("/usr/bin/bwrap"
                                                         if name == "bwrap" else str(self.binary))), \
             mock.patch.object(opencode.subprocess, "run", side_effect=fake_run):
            opencode.solve(
                root, "prompt", binary=str(self.binary), model="m",
                timeout=10, network=False, config=None, network_mode="proxy_only",
            )
        record = json.loads((root / "agent.json").read_text())
        self.assertEqual(record["network_mode"], "proxy_only")
        self.assertEqual(record["web_tools_used"], ["webfetch", "websearch"])
        self.assertIn("web_tool_used", record["taint_reasons"])
        self.assertNotIn("open_network", record["taint_reasons"])
        self.assertTrue(record["tainted"])

    def test_network_metadata_marks_open_track_tainted(self):
        root = runs.run_dir("open-run")
        root.mkdir(parents=True)
        (root / "recipe.json").write_text(json.dumps({
            "agent": {"network_mode": "host", "network_track": "open"},
        }))
        (root / "agent.json").write_text(json.dumps({
            "network_mode": "host", "web_tools_used": ["webfetch"],
            "taint_reasons": ["web_tool_used"], "tainted": True,
        }))
        meta = runs.network_metadata(root)
        self.assertEqual(meta["network_mode"], "host")
        self.assertEqual(meta["network_track"], "open")
        self.assertIn("open_network", meta["taint_reasons"])
        self.assertIn("web_tool_used", meta["taint_reasons"])
        self.assertTrue(meta["tainted"])


if __name__ == "__main__":
    unittest.main()
