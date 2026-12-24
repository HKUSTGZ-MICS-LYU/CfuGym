"""Host-side domain-allowlist HTTP CONNECT proxy over a Unix domain socket.

The solver container stays on Docker ``--network none`` and talks to this proxy
through the existing ``/run/cfubench/llm.sock`` + ``llm-relay`` loopback bridge
using standard ``HTTPS_PROXY=http://127.0.0.1:18080``.

Because the outbound TCP ``connect()`` happens in this host process, wrapping
``cfubench`` with a syscall proxy such as ``gcp``/``graftcp`` transparently
routes Codex's HTTPS traffic through the host tunnel while keeping non-allowlisted
destinations (for example ``github.com``) blocked with HTTP 403.
"""

from __future__ import annotations

from collections import Counter
import ipaddress
import os
from pathlib import Path
import re
import socket
import socketserver
import threading
from typing import Callable, Iterable


DEFAULT_CODEX_ALLOWED_HOSTS = (
    "chatgpt.com",
    "ab.chatgpt.com",
    "api.openai.com",
    "auth.openai.com",
    "auth0.openai.com",
    "platform.openai.com",
)
DEFAULT_ALLOWED_PORTS = (443, 80)
MAX_HEADER_BYTES = 16 * 1024
DEFAULT_CONNECT_TIMEOUT = 30.0
DEFAULT_IDLE_TIMEOUT = 300.0
MAX_CONCURRENT_TUNNELS = 64
_HOST_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$")


def normalize_host_pattern(raw: str) -> str:
    """Validate and normalize an allowlist hostname or ``*.example.com`` pattern."""
    text = str(raw or "").strip().lower().rstrip(".")
    if not text:
        raise ValueError("egress allowlist host must not be empty")
    if "://" in text or "/" in text or ":" in text or " " in text:
        raise ValueError(f"invalid egress allowlist host (expected hostname only): {raw!r}")
    if text.startswith("*."):
        suffix = text[2:]
        if not suffix or "." not in suffix or not _HOST_RE.fullmatch(suffix):
            raise ValueError(f"invalid wildcard egress allowlist pattern: {raw!r}")
        return text
    if not _HOST_RE.fullmatch(text):
        raise ValueError(f"invalid egress allowlist host: {raw!r}")
    try:
        ipaddress.ip_address(text)
    except ValueError:
        return text
    raise ValueError(f"IP literal not allowed in egress allowlist: {raw!r}")


def parse_allowlist(raw: str | None) -> tuple[str, ...]:
    """Parse a comma-separated list of extra allowlist host patterns."""
    if not raw or not str(raw).strip():
        return ()
    result: list[str] = []
    for item in str(raw).split(","):
        text = item.strip()
        if not text:
            continue
        pattern = normalize_host_pattern(text)
        if pattern not in result:
            result.append(pattern)
    return tuple(result)


def host_allowed(host: str, patterns: Iterable[str]) -> bool:
    """Return True iff ``host`` matches an explicit domain or ``*.domain`` suffix."""
    normalized = str(host or "").strip().lower().rstrip(".")
    if not normalized:
        return False
    try:
        ipaddress.ip_address(normalized)
        return False
    except ValueError:
        pass
    if not _HOST_RE.fullmatch(normalized):
        return False
    for raw in patterns:
        pattern = str(raw).strip().lower().rstrip(".")
        if not pattern:
            continue
        if pattern.startswith("*."):
            suffix = pattern[2:]
            if suffix and normalized.endswith("." + suffix):
                return True
        elif normalized == pattern:
            return True
    return False


def _parse_connect_target(target: str) -> tuple[str, int] | None:
    text = target.strip()
    if not text or text.startswith("["):
        return None
    host, sep, raw_port = text.rpartition(":")
    if not sep or not host or not raw_port.isdigit():
        return None
    port = int(raw_port)
    if not 1 <= port <= 65535:
        return None
    normalized = host.strip().lower().rstrip(".")
    if not _HOST_RE.fullmatch(normalized):
        return None
    return normalized, port


def _pump(source: socket.socket, target: socket.socket) -> None:
    try:
        while True:
            data = source.recv(65536)
            if not data:
                break
            target.sendall(data)
    except OSError:
        pass
    finally:
        try:
            target.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _send_error(client: socket.socket, status: int, reason: str) -> None:
    body = f"{status} {reason}\n".encode("ascii", "replace")
    header = (
        f"HTTP/1.1 {status} {reason}\r\n"
        "Content-Type: text/plain\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii", "replace")
    try:
        client.sendall(header + body)
    except OSError:
        pass


class _UnixConnectServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    block_on_close = False


class EgressProxy:
    """Thread-safe domain-allowlist CONNECT proxy listening on a Unix socket."""

    def __init__(
        self,
        *,
        listen_sock: Path,
        allowed_hosts: Iterable[str] = DEFAULT_CODEX_ALLOWED_HOSTS,
        allowed_ports: Iterable[int] = DEFAULT_ALLOWED_PORTS,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
        max_tunnels: int = MAX_CONCURRENT_TUNNELS,
        connector: Callable[[tuple[str, int], float], socket.socket] | None = None,
    ) -> None:
        self.listen_sock = Path(listen_sock)
        self.allowed_hosts = tuple(dict.fromkeys(normalize_host_pattern(h) for h in allowed_hosts))
        self.allowed_ports = tuple(sorted({int(p) for p in allowed_ports}))
        self.connect_timeout = float(connect_timeout)
        self.idle_timeout = float(idle_timeout)
        self._semaphore = threading.Semaphore(max(1, int(max_tunnels)))
        self._connector = connector or (lambda addr, timeout: socket.create_connection(addr, timeout=timeout))
        self._lock = threading.Lock()
        self._allowed_counts: Counter[str] = Counter()
        self._blocked_counts: Counter[str] = Counter()
        self._failed_counts: Counter[str] = Counter()
        self._server: _UnixConnectServer | None = None
        self._thread: threading.Thread | None = None

    def snapshot_audit(self) -> dict:
        with self._lock:
            return {
                "allowed_hosts": list(self.allowed_hosts),
                "allowed_ports": list(self.allowed_ports),
                "allowed": dict(sorted(self._allowed_counts.items())),
                "blocked": dict(sorted(self._blocked_counts.items())),
                "connect_failed": dict(sorted(self._failed_counts.items())),
            }

    def _record(self, bucket: str, key: str) -> None:
        with self._lock:
            if bucket == "allowed":
                self._allowed_counts[key] += 1
            elif bucket == "blocked":
                self._blocked_counts[key] += 1
            else:
                self._failed_counts[key] += 1

    def _handle_client(self, client: socket.socket) -> None:
        try:
            client.settimeout(self.connect_timeout)
            buf = bytearray()
            while b"\r\n\r\n" not in buf:
                if len(buf) >= MAX_HEADER_BYTES:
                    _send_error(client, 431, "Request Header Fields Too Large")
                    return
                chunk = client.recv(4096)
                if not chunk:
                    return
                buf.extend(chunk)
            header_end = buf.index(b"\r\n\r\n") + 4
            raw_head = bytes(buf[:header_end])
            remainder = bytes(buf[header_end:])
            lines = raw_head.decode("latin-1", "replace").split("\r\n")
            request_line = lines[0] if lines else ""
            parts = request_line.split()
            if len(parts) != 3 or not parts[2].startswith("HTTP/1."):
                _send_error(client, 400, "Bad Request")
                return
            method, target, _version = parts
            if method.upper() != "CONNECT":
                _send_error(client, 405, "Method Not Allowed")
                return
            parsed = _parse_connect_target(target)
            if parsed is None:
                self._record("blocked", f"invalid:{target[:80]}")
                _send_error(client, 400, "Bad Request")
                return
            host, port = parsed
            key = f"{host}:{port}"
            if port not in self.allowed_ports or not host_allowed(host, self.allowed_hosts):
                self._record("blocked", key)
                _send_error(client, 403, "Forbidden")
                return
            try:
                upstream = self._connector((host, port), self.connect_timeout)
            except OSError:
                self._record("failed", key)
                _send_error(client, 502, "Bad Gateway")
                return
            try:
                self._record("allowed", key)
                client.settimeout(self.idle_timeout)
                upstream.settimeout(self.idle_timeout)
                client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                if remainder:
                    upstream.sendall(remainder)
                forward = threading.Thread(target=_pump, args=(client, upstream), daemon=True)
                forward.start()
                _pump(upstream, client)
                forward.join(timeout=5)
            except OSError:
                pass
            finally:
                try:
                    upstream.close()
                except OSError:
                    pass
        except OSError:
            pass
        finally:
            try:
                client.close()
            except OSError:
                pass

    def start(self) -> "EgressProxy":
        if self._server is not None:
            raise RuntimeError("egress proxy already started")
        proxy = self

        class _Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                if not proxy._semaphore.acquire(blocking=False):
                    _send_error(self.request, 503, "Service Unavailable")
                    return
                try:
                    proxy._handle_client(self.request)
                finally:
                    proxy._semaphore.release()

        self.listen_sock.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.listen_sock.exists():
            self.listen_sock.unlink()
        server = _UnixConnectServer(str(self.listen_sock), _Handler)
        os.chmod(self.listen_sock, 0o600)
        self._server = server
        self._thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except OSError:
                pass
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        if self.listen_sock.exists():
            try:
                self.listen_sock.unlink()
            except OSError:
                pass

    def __enter__(self) -> "EgressProxy":
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.stop()
