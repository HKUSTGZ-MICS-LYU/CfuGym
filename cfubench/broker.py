"""Host-side control socket for explicit in-sandbox ``bench check/submit``.

The broker never mounts the host checkout into the solver. It snapshots the
declared work tree, runs only host-side admission checks or atomic sealing, and
returns bounded, sanitized feedback.
"""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from uuid import uuid4

from agents.cfu_design_agent.runtime import source_visibility

from . import runs


CLIENT_PATH = Path(__file__).resolve().parent / 'client' / 'bench'
MAX_REQUEST = 64 * 1024
MAX_CHECKS = 20
OOC_PROBE_TIMEOUT_S = 240.0
OOC_PROBE_RESERVE_S = 600.0
OOC_PROBE_MAX_CALLS = 1
OOC_PROBE_MIN_SECONDS = 10.0
OOC_PROBE_SCRIPT = (Path(__file__).resolve().parents[1]
                    / 'skills/cfu-designer/scripts/vivado_ooc_report.py')


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    block_on_close = False


class ControlBroker:
    """One session-scoped control endpoint. Requests are serialized."""

    def __init__(self, root: Path, *, max_checks: int = MAX_CHECKS,
                 timeout_s: float | None = None, timing_runner=None):
        self.root = Path(root).resolve()
        self.max_checks = max_checks
        self.timeout_s = timeout_s
        self.started = time.monotonic()
        self.timing_runner = timing_runner
        self.timing_calls = 0
        self.timing_records = []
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

    def _task_config(self):
        try:
            record = json.loads((self.root / 'task.json').read_text(encoding='utf-8'))
            task = record.get('task') if isinstance(record, dict) else None
            return task if isinstance(task, dict) else {}
        except (OSError, ValueError):
            return {}

    def _timing_files(self):
        directory = self.root / 'scratch' / 'hw_out' / 'rtl'
        if not directory.is_dir() or directory.is_symlink():
            return None, 'Run `selftest --mode hw` or `selftest --mode timing` first to generate AgentCfu RTL.'
        files = []
        total = 0
        for path in sorted(directory.rglob('*')):
            if not path.is_file():
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
                return None, 'Timing RTL contains an unsafe path or symlink.'
            if path.suffix.lower() not in ('.v', '.sv'):
                continue
            total += path.stat().st_size
            if total > 32 * 1024 * 1024:
                return None, 'Timing RTL fileset exceeds the 32 MiB probe limit.'
            files.append(path.resolve())
        if not files:
            return None, 'No Verilog RTL found under /scratch/hw_out/rtl.'
        return files, None

    def _default_timing_runner(self, task, files, timeout):
        with tempfile.TemporaryDirectory(prefix='cfubench-ooc-') as tmp:
            root = Path(tmp)
            rtl_root = root / 'rtl'
            rtl_root.mkdir()
            staged = []
            for path in files:
                dest = rtl_root / path.name
                shutil.copyfile(path, dest)
                staged.append(dest)
            out = root / 'out'
            argv = [sys.executable, str(OOC_PROBE_SCRIPT),
                    '--run-dir', str(root), '--rtl-root', str(rtl_root),
                    '--out-dir', str(out),
                    '--part', str(task.get('fpga_part') or 'xcau25p-ffvb676-2-e'),
                    '--target-frequency-mhz', str(task.get('target_frequency_mhz') or 100.0),
                    '--threads', str(task.get('vivado_threads') or 4),
                    '--timeout', str(timeout)]
            for path in staged:
                argv += ['--rtl', str(path)]
            subprocess.run(argv, check=False, timeout=timeout + 15)
            summary_path = out / 'summary.json'
            if not summary_path.is_file():
                raise RuntimeError('OOC probe produced no summary')
            summary = json.loads(summary_path.read_text(encoding='utf-8'))
            if not isinstance(summary, dict) or summary.get('schema') != 'cfubench-vivado-ooc/1':
                raise RuntimeError('OOC probe summary is invalid')
            return summary

    def _timing_slot(self):
        directory = Path(__file__).resolve().parents[1] / 'agents/generated'
        directory.mkdir(parents=True, exist_ok=True)
        try:
            slots = int(os.getenv('CFU_VIVADO_PROBE_SLOTS', '1'))
        except ValueError:
            slots = 0
        if not 1 <= slots <= 16:
            return None
        for index in range(slots):
            try:
                fd = os.open(directory / f'.vivado-probe-slot-{index}.lock',
                             os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            except OSError:
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            return fd
        return None

    def _record_timing(self, record):
        self.timing_records.append(record)
        path = self.root / 'timing_probes.json'
        temp = path.with_name(uuid4().hex + '.tmp')
        try:
            temp.write_text(json.dumps(self.timing_records, indent=2, sort_keys=True) + '\n',
                            encoding='utf-8')
            os.replace(temp, path)
        finally:
            try:
                temp.unlink()
            except OSError:
                pass

    def _handle_timing(self):
        task = self._task_config()
        if task.get('cost_backend') != 'vivado':
            return {'ok': False, 'status': 'timing_probe_unavailable', 'exit_code': 2,
                    'message': 'The host Vivado OOC timing probe is only available for Vivado tasks.'}
        if self.timing_calls >= OOC_PROBE_MAX_CALLS:
            return {'ok': False, 'status': 'timing_probe_quota_exhausted', 'exit_code': 2,
                    'message': f'Host timing probe quota exhausted ({self.timing_calls}/{OOC_PROBE_MAX_CALLS}).'}
        allowed = OOC_PROBE_TIMEOUT_S
        if self.timeout_s is not None:
            remaining = self.timeout_s - (time.monotonic() - self.started)
            allowed = min(allowed, remaining - OOC_PROBE_RESERVE_S)
            if allowed < OOC_PROBE_MIN_SECONDS:
                return {'ok': False, 'status': 'timing_probe_budget_exhausted', 'exit_code': 2,
                        'message': 'Not enough solve wall-clock budget for a timing probe; finalize the submission.'}
        files, error = self._timing_files()
        if error:
            return {'ok': False, 'status': 'timing_probe_rtl_missing', 'exit_code': 2,
                    'message': error}
        slot = self._timing_slot()
        if slot is None:
            return {'ok': False, 'status': 'timing_probe_busy', 'exit_code': 2,
                    'message': 'A host Vivado probe slot is busy; continue without waiting.'}
        self.timing_calls += 1
        started = time.monotonic()
        record = {'call': self.timing_calls, 'timeout_seconds': round(allowed, 3)}
        try:
            runner = self.timing_runner or self._default_timing_runner
            summary = runner(task, files, allowed)
            if not isinstance(summary, dict):
                raise RuntimeError('timing runner returned no summary')
            record.update({
                'status': summary.get('status'),
                'timing_closed': summary.get('timing_closed'),
                'setup_slack_ns': summary.get('setup_slack_ns'),
                'hold_slack_ns': summary.get('hold_slack_ns'),
                'lut': summary.get('lut'),
                'ff': summary.get('ff'),
                'bram_36k': summary.get('bram_36k'),
                'dsp': summary.get('dsp'),
                'elapsed_seconds': round(time.monotonic() - started, 3),
            })
            self._record_timing(record)
            if summary.get('status') != 'ok':
                return {'ok': False, 'status': 'timing_probe_failed', 'exit_code': 2,
                        'probe': 'vivado_ooc', 'evidence': summary,
                        'calls_used': self.timing_calls,
                        'message': 'Host Vivado OOC probe did not complete; see evidence.issues.'}
            return {'ok': True, 'status': 'ok', 'exit_code': 0,
                    'probe': 'vivado_ooc', 'evidence': summary,
                    'calls_used': self.timing_calls,
                    'message': ('Out-of-context CFU estimate only; it excludes whole-SoC boundary paths, '
                                'routing, whole-SoC hold closure, and final Fmax.')}
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            record.update({'status': 'failed', 'error': str(exc)[:500],
                           'elapsed_seconds': round(time.monotonic() - started, 3)})
            self._record_timing(record)
            return {'ok': False, 'status': 'timing_probe_failed', 'exit_code': 2,
                    'message': 'Host Vivado OOC probe failed; continue with available evidence.'}
        finally:
            try:
                fcntl.flock(slot, fcntl.LOCK_UN)
            finally:
                os.close(slot)

    def handle(self, request):
        with self._lock:
            action = str(request.get('action') or '').strip().lower()
            if action == 'check':
                return self._handle_check()
            if action == 'submit':
                return self._handle_submit()
            if action == 'timing':
                return self._handle_timing()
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
