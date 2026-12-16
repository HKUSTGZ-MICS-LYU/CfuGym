"""Run a standalone OpenCode CLI in a minimal Linux mount/PID namespace."""

import json
from pathlib import Path
import shutil
import subprocess
import time

from . import runs


def sandbox(work, binary, *, network=False, config=None, control_socket=None,
            client_path=None, platform_repo=None):
    executable = shutil.which(binary)
    if not executable or not Path(executable).is_file() or not shutil.which('bwrap'):
        raise ValueError('OpenCode and bubblewrap (bwrap) are required; no unsandboxed fallback')
    argv = [shutil.which('bwrap'), '--die-with-parent', '--new-session', '--unshare-all',
            '--cap-drop', 'ALL', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
            '--dir', '/home/agent', '--setenv', 'HOME', '/home/agent',
            '--setenv', 'PATH', '/opt/cfubench:/usr/local/bin:/usr/bin:/bin',
            '--setenv', 'OPENCODE_DISABLE_AUTOUPDATE', 'true',
            '--setenv', 'OPENCODE_DISABLE_MODELS_FETCH', 'true']
    for path in ('/usr', '/bin', '/lib', '/lib64', '/etc/ssl/certs', '/etc/hosts',
                 '/etc/nsswitch.conf', '/etc/resolv.conf', '/etc/localtime'):
        if Path(path).exists():
            argv += ['--ro-bind', path, path]
    if network:
        argv += ['--share-net']
    if config:
        if not config.is_file() or config.suffix != '.json':
            raise ValueError('expected a dedicated OpenCode config file')
        argv += ['--ro-bind', str(config.resolve()), '/config/opencode.json',
                 '--setenv', 'OPENCODE_CONFIG', '/config/opencode.json']
    if control_socket:
        source = Path(control_socket)
        if not source.is_socket():
            raise ValueError('control socket does not exist')
        if client_path is None or not Path(client_path).is_file():
            raise ValueError('bench client script is missing')
        argv += ['--dir', '/run/cfubench', '--dir', '/opt/cfubench',
                 '--bind', str(source.resolve()),
                 '/run/cfubench/control.sock',
                 '--setenv', 'CFUBENCH_CONTROL_SOCK', '/run/cfubench/control.sock',
                 '--ro-bind', str(Path(client_path).resolve()), '/opt/cfubench/bench']
    if platform_repo:
        source = Path(platform_repo)
        if not source.is_dir():
            raise ValueError('platform snapshot is missing')
        argv += ['--dir', '/platform', '--ro-bind', str(source.resolve()), '/platform/repo']
    return argv + ['--ro-bind', str(Path(executable).resolve()), '/opt/opencode',
                   '--bind', str(work.resolve()), '/work', '--chdir', '/work', '--', '/opt/opencode']


def solve(root, instruction, *, binary, model, timeout, network, config,
          control_socket=None, client_path=None, platform_repo=None):
    command = sandbox(root / 'work', binary, network=network, config=config,
                      control_socket=control_socket, client_path=client_path,
                      platform_repo=platform_repo)
    argv = command + ['run', '--standalone', '--format', 'json', '--auto', '--model', model, instruction]
    start = time.monotonic()
    status = 'agent_error'
    code = None
    # Never inherit credentials, developer configuration, or the host's OpenCode server.
    with (root / 'events.jsonl').open('xb') as output, (root / 'stderr.log').open('xb') as err:
        try:
            proc = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=output, stderr=err,
                                  timeout=timeout, env={'LANG': 'C.UTF-8'})
            code = proc.returncode
            if code == 0:
                status = 'completed'
        except subprocess.TimeoutExpired:
            status = 'timeout'
    # Some clients emit provider errors in JSON while exiting successfully.
    if status == 'completed':
        with (root / 'events.jsonl').open('rb') as log:
            while line := log.readline(4 * 1024 * 1024 + 1):
                if len(line) > 4 * 1024 * 1024:
                    status = 'oversized_event'
                    break
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if isinstance(event, dict) and event.get('type') == 'error':
                    status = 'agent_error'
                    break
    record = {'status': status, 'exit_code': code, 'elapsed_ms': round(1000 * (time.monotonic() - start))}
    runs.publish(root / 'agent.json', record)
    if status != 'completed':
        raise ValueError(f'OpenCode {status}; inspect private logs in {root}')
