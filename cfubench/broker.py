"""Host-side control socket for explicit in-sandbox ``bench check/submit``.

The broker never mounts the host checkout into the solver. It snapshots the
declared work tree, runs only host-side admission checks or atomic sealing, and
returns bounded, sanitized feedback.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import socket
import socketserver
import tempfile
import threading
from uuid import uuid4

from agents.cfu_design_agent.runtime import source_visibility

from . import runs


CLIENT_PATH = Path(__file__).resolve().parent / 'client' / 'bench'
MAX_REQUEST = 64 * 1024
MAX_CHECKS = 20


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    block_on_close = False


class ControlBroker:
    """One session-scoped control endpoint. Requests are serialized."""

    def __init__(self, root: Path, *, max_checks: int = MAX_CHECKS):
        self.root = Path(root).resolve()
        self.max_checks = max_checks
        self.checks = 0
        self.sealed = None
        self._lock = threading.Lock()
        self._server = None
        self._thread = None
        self._dir = None
        self.socket_path = None

    @property
    def client_path(self):
        return CLIENT_PATH

    def _clean(self, text):
        value = source_visibility.mask_file_view(str(text), 'broker.txt')
        value = value.replace(str(self.root), '<run>')
        value = re.sub(r'agents/generated/runs/[A-Za-z0-9_-]+/workspace/', '', value)
        return value[:4000]

    def preview_ready(self):
        """Return (ready, sanitized_reason) for auto-seal without mutating state."""
        with self._lock:
            if self.sealed is not None or (self.root / 'submission.json').exists():
                return True, None
            try:
                runs.preview(self.root)
            except (ValueError, OSError) as exc:
                return False, self._clean(exc)
            return True, None

    def _sealed_response(self):
        return {'ok': True, 'status': 'sealed', 'exit_code': 0,
                'candidate_digest': self.sealed['candidate_digest'],
                'message': 'Submission already sealed; later changes do not replace it. Exit now.'}

    def _handle_check(self):
        from . import grading

        if self.sealed is not None:
            return self._sealed_response()
        if self.checks >= self.max_checks:
            return {'ok': False, 'status': 'check_budget_exhausted', 'exit_code': 2,
                    'message': f'check budget exhausted ({self.checks}/{self.max_checks})'}
        self.checks += 1
        evaluation = 'check_' + uuid4().hex
        try:
            task, receipt, sources = runs.preview(self.root)
        except ValueError as exc:
            return {'ok': False, 'status': 'invalid', 'exit_code': 1,
                    'reason': self._clean(exc), 'checks_used': self.checks}
        report = grading.check_sources(task, evaluation, sources)
        checks_dir = self.root / 'checks'
        checks_dir.mkdir(mode=0o700, exist_ok=True)
        runs.publish(checks_dir / (evaluation + '.json'), report)
        if report['status'] == 'admitted':
            return {'ok': True, 'status': 'admitted', 'exit_code': 0,
                    'candidate_digest': receipt['candidate_digest'],
                    'evaluation_id': evaluation, 'checks_used': self.checks,
                    'message': 'Static preflight passed: paths, protected inputs, integrity and usage checks are valid. '
                               'This does not compile, simulate, measure or score the candidate. Run bench submit to freeze it.'}
        return {'ok': False, 'status': report['status'], 'exit_code': 1 if report['status'] == 'invalid' else 2,
                'reason': self._clean(report.get('reason', '')), 'checks_used': self.checks}

    def _handle_submit(self):
        if self.sealed is not None:
            return self._sealed_response()
        try:
            receipt = runs.seal(self.root, require_agent=False)
        except (ValueError, OSError) as exc:
            return {'ok': False, 'status': 'invalid', 'exit_code': 1, 'reason': self._clean(exc)}
        self.sealed = receipt
        return {'ok': True, 'status': 'sealed', 'exit_code': 0,
                'candidate_digest': receipt['candidate_digest'],
                'message': 'Submission sealed. Exit now; later edits do not replace this answer.'}

    def handle(self, request):
        with self._lock:
            action = str(request.get('action') or '').strip().lower()
            if action == 'check':
                return self._handle_check()
            if action == 'submit':
                return self._handle_submit()
            return {'ok': False, 'status': 'invalid_action', 'exit_code': 2}

    def start(self):
        if self._server is not None:
            raise RuntimeError('broker already started')
        self._dir = Path(tempfile.mkdtemp(prefix='cfubench-control-'))
        self.socket_path = self._dir / 'control.sock'

        class Handler(socketserver.StreamRequestHandler):
            def handle(handler_self):
                handler_self.request.settimeout(30)
                line = handler_self.rfile.readline(MAX_REQUEST + 1)
                if not line or len(line) > MAX_REQUEST:
                    payload = {'ok': False, 'status': 'invalid_request', 'exit_code': 2}
                else:
                    try:
                        request = json.loads(line.decode('utf-8'))
                        if not isinstance(request, dict):
                            raise ValueError('request must be an object')
                        payload = handler_self.server.broker.handle(request)
                    except (ValueError, UnicodeError):
                        payload = {'ok': False, 'status': 'invalid_request', 'exit_code': 2}
                raw = (json.dumps(payload, ensure_ascii=False) + '\n').encode('utf-8')
                try:
                    handler_self.wfile.write(raw)
                except OSError:
                    pass

        server = _Server(str(self.socket_path), Handler)
        server.broker = self
        os.chmod(self.socket_path, 0o600)
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        self._thread.start()
        return self

    def stop(self):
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
        if self._dir is not None:
            try:
                if self.socket_path is not None and self.socket_path.exists():
                    self.socket_path.unlink()
                self._dir.rmdir()
            except OSError:
                pass
            self._dir = None
            self.socket_path = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *_exc):
        self.stop()
