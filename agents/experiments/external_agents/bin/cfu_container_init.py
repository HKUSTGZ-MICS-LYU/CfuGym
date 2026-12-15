#!/usr/bin/env python3
"""Stdlib-only sandbox entrypoint bridge and `cfu-submit` client.

Runs inside an unnetworked sandbox (`bwrap --unshare-net` or `docker --network none`).

Modes:
1. Default / invoked via `cfu-submit` argv[0] or `--submit`:
   Sends a submission or finalize request over a mounted Unix domain socket
   (`submit.sock`) to Host VerifyBroker and prints the verification verdict.
2. Bridge mode (`--bridge ... -- <cmd...>`):
   Starts a background TCP `127.0.0.1:<port>` -> UDS (`llm.sock`) byte forwarder,
   runs the wrapped agent command, and tears down cleanly on exit/SIGTERM.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import select
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time


DEFAULT_LISTEN_PORT = 18080
DEFAULT_LLM_SOCK = "/run/cfugym/llm.sock"
DEFAULT_SUBMIT_SOCK = "/run/cfugym/submit.sock"


def _bridge_connection(client_sock: socket.socket, uds_path: str) -> None:
    upstream: socket.socket | None = None
    try:
        upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        upstream.connect(uds_path)
        sockets = [client_sock, upstream]
        while sockets:
            readable, _, exceptional = select.select(sockets, [], sockets, 30.0)
            if exceptional:
                break
            if not readable:
                continue
            for sock in readable:
                peer = upstream if sock is client_sock else client_sock
                try:
                    data = sock.recv(65536)
                except OSError:
                    data = b""
                if not data:
                    return
                peer.sendall(data)
    except OSError:
        return
    finally:
        for sock in (client_sock, upstream):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass


class _ThreadingTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _start_tcp_to_uds_bridge(host: str, port: int, uds_path: str) -> tuple[_ThreadingTCPServer, int]:
    class _Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            _bridge_connection(self.request, uds_path)

    server = _ThreadingTCPServer((host, port), _Handler)
    actual_port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    thread.start()
    return server, actual_port


def _wait_for_tcp(host: str, port: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.25):
                return
        except OSError:
            time.sleep(0.02)
    raise RuntimeError(f"TCP-to-UDS bridge failed to bind {host}:{port}")


def _run_bridge(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Run command behind a local TCP-to-UDS LLM bridge.")
    parser.add_argument("--bridge", action="store_true", help="Run in bridge mode.")
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=int(os.environ.get("CFUGYM_PROXY_PORT", DEFAULT_LISTEN_PORT)))
    parser.add_argument("--llm-sock", default=os.environ.get("CFUGYM_LLM_SOCK", DEFAULT_LLM_SOCK))
    parser.add_argument("--submit-sock", default=os.environ.get("CFUGYM_SUBMIT_SOCK", DEFAULT_SUBMIT_SOCK))
    parser.add_argument("--stdin-file", default="", help="Optional file path wired to child stdin.")
    parser.add_argument("--port-env", default="", help="Optional env var set to actual bound port.")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("cfu_container_init: missing command after --", file=sys.stderr)
        return 2

    server, actual_port = _start_tcp_to_uds_bridge(args.listen_host, args.listen_port, args.llm_sock)
    child: subprocess.Popen | None = None

    def _forward_signal(signum, _frame):
        if child is not None and child.poll() is None:
            try:
                child.send_signal(signum)
            except OSError:
                pass

    prev_term = signal.signal(signal.SIGTERM, _forward_signal)
    prev_int = signal.signal(signal.SIGINT, _forward_signal)
    stdin_handle = None
    try:
        _wait_for_tcp(args.listen_host, actual_port)
        env = dict(os.environ)
        env["CFUGYM_SUBMIT_SOCK"] = args.submit_sock
        env["CFUGYM_LLM_SOCK"] = args.llm_sock
        env["CFUGYM_PROXY_PORT"] = str(actual_port)
        if args.port_env:
            env[args.port_env] = str(actual_port)
        if args.stdin_file:
            stdin_handle = Path(args.stdin_file).open("rb")
        child = subprocess.Popen(cmd, env=env, stdin=stdin_handle if stdin_handle is not None else None)
        return int(child.wait())
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
        if stdin_handle is not None:
            try:
                stdin_handle.close()
            except OSError:
                pass
        try:
            server.shutdown()
            server.server_close()
        except OSError:
            pass


def _format_submit_response(resp: dict) -> str:
    lines: list[str] = []
    status = str(resp.get("status") or "unknown")
    sub_idx = resp.get("submission_index")
    max_sub = resp.get("max_submissions")
    remaining = resp.get("remaining_submissions")
    header = f"cfu-submit status={status}"
    if sub_idx is not None and max_sub is not None:
        header += f" submission={sub_idx}/{max_sub}"
    if remaining is not None:
        header += f" remaining={remaining}"
    lines.append(header)
    if resp.get("message"):
        lines.append(f"message: {resp['message']}")
    warnings = resp.get("warnings") or []
    for item in warnings:
        lines.append(f"warning: {item}")
    gates = resp.get("gates") or {}
    if gates:
        lines.append("gates:")
        for rung, info in gates.items():
            if not isinstance(info, dict):
                lines.append(f"  - {rung}: {info}")
                continue
            verdict = "PASS" if info.get("ok") else ("SKIP" if info.get("skipped") else "FAIL")
            reason = info.get("terminal_reason") or info.get("reason") or ""
            suffix = f" ({reason})" if reason else ""
            lines.append(f"  - {rung}: {verdict}{suffix}")
    metrics = resp.get("metrics") or {}
    if metrics:
        lines.append("metrics:")
        for key in ("reference_cycles", "cfu_cycles", "speedup", "speedup_x100",
                    "yosys_cells", "vivado_cfu_lut", "vivado_cfu_ff", "vivado_cfu_wns"):
            if metrics.get(key) is not None:
                lines.append(f"  {key}: {metrics[key]}")
    if resp.get("incumbent"):
        lines.append(f"incumbent: {resp['incumbent']}")
    errors = resp.get("errors") or []
    if errors:
        lines.append("errors:")
        for err in errors:
            lines.append(f"  - {err}")
    if resp.get("log_excerpts"):
        lines.append("log_excerpts:")
        for excerpt in resp["log_excerpts"]:
            lines.append(str(excerpt))
    if resp.get("stop_session"):
        lines.append("session_control: ALL_GATES_PASSED (session complete; you may exit now)")
    return "\n".join(lines)


def _format_check_hw_response(resp: dict) -> str:
    lines: list[str] = [f"cfu-check-hw status={resp.get('status') or 'unknown'}"]
    if resp.get("message"):
        lines.append(f"message: {resp['message']}")
    if resp.get("verilog_path"):
        lines.append(f"verilog_path: {resp['verilog_path']}")
    for err in resp.get("errors") or []:
        lines.append(f"error: {err}")
    for excerpt in resp.get("log_excerpts") or []:
        lines.append(str(excerpt))
    return "\n".join(lines)


def _send_broker_request(submit_sock: str, payload: dict, *, prog: str) -> dict | None:
    raw_chunks: list[bytes] = []
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.connect(submit_sock)
            sock.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            sock.shutdown(socket.SHUT_WR)
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                raw_chunks.append(chunk)
    except OSError as exc:
        print(f"{prog} error: failed to reach verify broker at {submit_sock}: {exc}", file=sys.stderr)
        return None

    raw_text = b"".join(raw_chunks).decode("utf-8", errors="replace").strip()
    if not raw_text:
        print(f"{prog} error: empty response from verify broker", file=sys.stderr)
        return None
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as exc:
        print(f"{prog} error: invalid broker JSON response ({exc}): {raw_text[:400]}", file=sys.stderr)
        return None


def _run_check_hw(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="cfu-check-hw",
        description="Run fast Host hardware elaboration/lint without consuming a cfu-submit slot.",
    )
    parser.add_argument("--check-hw", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--submit-sock", default=os.environ.get("CFUGYM_SUBMIT_SOCK", DEFAULT_SUBMIT_SOCK))
    parser.add_argument("--json", action="store_true", help="Print raw JSON response.")
    args = parser.parse_args(argv)

    resp = _send_broker_request(args.submit_sock, {"action": "check_hw"}, prog="cfu-check-hw")
    if resp is None:
        return 2
    if args.json:
        print(json.dumps(resp, indent=2, ensure_ascii=False))
    else:
        print(_format_check_hw_response(resp))
    return int(resp.get("exit_code", 1 if not resp.get("ok") else 0))


def _run_submit(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="cfu-submit",
        description="Submit the current CFU design in workspace/ to Host official verification.",
    )
    parser.add_argument("--submit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--submit-sock", default=os.environ.get("CFUGYM_SUBMIT_SOCK", DEFAULT_SUBMIT_SOCK))
    parser.add_argument("--note", default="", help="Optional summary note for this candidate submission.")
    parser.add_argument("--finalize", action="store_true", help="Finalize a --loop optimization session.")
    parser.add_argument("--json", action="store_true", help="Print raw JSON response.")
    args = parser.parse_args(argv)

    payload = {
        "action": "finalize" if args.finalize else "submit",
        "note": str(args.note or ""),
    }
    resp = _send_broker_request(args.submit_sock, payload, prog="cfu-submit")
    if resp is None:
        return 2

    if args.json:
        print(json.dumps(resp, indent=2, ensure_ascii=False))
    else:
        print(_format_submit_response(resp))

    return int(resp.get("exit_code", 1 if not resp.get("ok") else 0))


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    invoked_as = Path(sys.argv[0]).name if sys.argv else ""
    if invoked_as == "cfu-check-hw" or "--check-hw" in args:
        return _run_check_hw(args)
    if "--bridge" in args and "--submit" not in args and invoked_as != "cfu-submit":
        return _run_bridge(args)
    return _run_submit(args)


if __name__ == "__main__":
    raise SystemExit(main())
