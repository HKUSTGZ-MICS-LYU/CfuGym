"""Run a standalone OpenCode CLI in a minimal Linux mount/PID namespace."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from uuid import uuid4

from . import runs


DOCKER_ENV_KEYS = (
    'PATH', 'HOME', 'DOCKER_HOST', 'DOCKER_CONTEXT', 'DOCKER_CONFIG',
    'DOCKER_TLS_VERIFY', 'DOCKER_CERT_PATH', 'XDG_RUNTIME_DIR',
)

PLAN_TIMEOUT_SECONDS = 600
PLAN_PHASE_PREFIX = (
    "PLAN PHASE ONLY. Do not edit workspace files, run build/submit commands, "
    "or seal the submission yet. Inspect and Analyze the workload, baseline/"
    "profile, CFU interface, editable files, and public checks. Return a concise "
    "implementation plan containing: (1) the target hot loop and correctness "
    "invariants; (2) the CFU interface/datapath and estimated cell cost; (3) the "
    "exact editable files to change; (4) verification commands and success "
    "criteria; (5) the main risks. The implementation phase will follow in this "
    "same session.\n\n"
)
BUILD_PHASE_PROMPT = (
    "The plan phase is complete. Now switch to implementation and execute the "
    "plan to finish the original task in this workspace. Follow the original "
    "task instructions and editable-file boundaries, implement both hardware and "
    "workload changes, run public selftest and checks, and call `bench submit` "
    "once a valid candidate is ready. Do not leave an unsealed candidate when "
    "the budget or timeout is near."
)


def _inspect_events(path, start, end):
    """Return (first valid session ID, provider error seen, oversized line)."""
    session_id = None
    error_seen = False
    oversized = False
    with path.open('rb') as log:
        log.seek(start)
        while end is None or log.tell() < end:
            line = log.readline(4 * 1024 * 1024 + 1)
            if not line:
                break
            if len(line) > 4 * 1024 * 1024:
                oversized = True
                break
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(event, dict):
                continue
            if session_id is None:
                candidate = event.get('sessionID')
                if (isinstance(candidate, str)
                        and re.fullmatch(r'[A-Za-z0-9_-]{1,200}', candidate)):
                    session_id = candidate
            if event.get('type') == 'error':
                error_seen = True
    return session_id, error_seen, oversized


def _web_tools_used(path):
    """Return sorted names of web/search tools used in an event log."""
    names = set()
    try:
        with Path(path).open("rb") as log:
            for line in log:
                if len(line) > 4 * 1024 * 1024:
                    continue
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(event, dict) or event.get("type") != "tool_use":
                    continue
                part = event.get("part")
                if not isinstance(part, dict):
                    continue
                tool = part.get("tool")
                if isinstance(tool, str) and tool in ("webfetch", "websearch"):
                    names.add(tool)
    except OSError:
        return []
    return sorted(names)


def _docker_env():
    """Keep client settings needed by Docker while never passing secrets to the container."""
    env = {key: os.environ[key] for key in DOCKER_ENV_KEYS if key in os.environ}
    env.setdefault('LANG', 'C.UTF-8')
    return env


def _docker_remove(container_name):
    docker = shutil.which('docker')
    if not docker:
        return
    try:
        subprocess.run([docker, 'rm', '-f', container_name],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=30, env=_docker_env())
    except (OSError, subprocess.SubprocessError):
        pass


def sandbox(work, binary, *, network=False, config=None, control_socket=None,
            client_path=None, platform_repo=None, home=None, read_only=False):
    executable = shutil.which(binary)
    if not executable or not Path(executable).is_file() or not shutil.which('bwrap'):
        raise ValueError('OpenCode and bubblewrap (bwrap) are required; no unsandboxed fallback')
    argv = [shutil.which('bwrap'), '--die-with-parent', '--new-session', '--unshare-all',
            '--cap-drop', 'ALL', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
            '--setenv', 'HOME', '/home/agent',
            '--setenv', 'PATH', '/opt/cfubench:/usr/local/bin:/usr/bin:/bin',
            '--setenv', 'OPENCODE_DISABLE_AUTOUPDATE', 'true',
            '--setenv', 'OPENCODE_DISABLE_MODELS_FETCH', 'true']
    if home is not None:
        home = Path(home)
        if not home.is_dir():
            raise ValueError('sandbox home directory does not exist')
        argv += ['--dir', '/home', '--bind', str(home.resolve()), '/home/agent']
    else:
        argv += ['--dir', '/home/agent']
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
    work_mount = '--ro-bind' if read_only else '--bind'
    return argv + ['--ro-bind', str(Path(executable).resolve()), '/opt/opencode',
                   work_mount, str(work.resolve()), '/work', '--chdir', '/work',
                   '--', '/opt/opencode']


def docker_image_digest(image, *, platform_digest=None):
    """Return the immutable image ID and enforce the platform manifest label."""
    docker = shutil.which('docker')
    if not docker:
        raise ValueError('Docker CLI is required for --image')
    try:
        output = subprocess.check_output(
            [docker, 'image', 'inspect', '--format', '{{json .}}', image],
            text=True, env=_docker_env(), stderr=subprocess.PIPE,
        )
        data = json.loads(output)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode('utf-8', 'replace')
        if 'permission denied' in (stderr or '').lower():
            raise ValueError(
                'Docker daemon is not accessible (permission denied); run with a user '
                "in the docker group, or prefix the command with: sg docker -c '...'"
            ) from exc
        raise ValueError(f'solver image not found or unreadable: {image}') from exc
    except (ValueError, OSError) as exc:
        raise ValueError(f'solver image not found or unreadable: {image}') from exc
    if not isinstance(data, dict):
        raise ValueError(f'solver image not found or unreadable: {image}')
    identity = data.get('Id')
    labels = (data.get('Config') or {}).get('Labels') or {}
    label = labels.get('cfubench.platform.manifest_digest')
    if not isinstance(identity, str) or not identity:
        raise ValueError(f'solver image has no image ID: {image}')
    if platform_digest is not None and label != platform_digest:
        raise ValueError('solver image platform digest does not match this task snapshot')
    return identity


def docker_sandbox(root, binary, *, image, container_name, network=False, config=None,
                   control_socket=None, read_only_work=False, llm_socket=None):
    """Build a Docker run command for the immutable solver image (Zone A)."""
    docker = shutil.which('docker')
    if not docker:
        raise ValueError('Docker CLI is required for --image')
    executable = shutil.which(binary)
    if not executable or not Path(executable).is_file():
        raise ValueError('OpenCode executable is required for --image')
    if not image:
        raise ValueError('a solver image is required')
    root = Path(root).resolve()
    work = root / 'work'
    scratch = root / 'scratch'
    home = root / 'home'
    for path in (scratch, home):
        path.mkdir(mode=0o700, exist_ok=True)
    argv = [
        docker, 'run', '--rm', '--name', container_name,
        '--user', f'{os.getuid()}:{os.getgid()}',
        '--read-only', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
        '--pids-limit', os.environ.get('CFUBENCH_DOCKER_PIDS', '1024'),
        '--memory', os.environ.get('CFUBENCH_DOCKER_MEMORY', '12g'),
        '--cpus', os.environ.get('CFUBENCH_DOCKER_CPUS', '8'),
        '--network', 'host' if network else 'none',
        '--tmpfs', '/tmp:rw,exec,size=1g',
        '--workdir', '/work',
        '--mount', (f'type=bind,source={work},target=/work'
                    + (',readonly' if read_only_work else '')),
        '--mount', f'type=bind,source={scratch},target=/scratch',
        '--mount', f'type=bind,source={home},target=/home/agent',
        '--mount', f'type=bind,source={Path(executable).resolve()},target=/opt/opencode,readonly',
        '--env', 'LANG=C.UTF-8',
    ]
    if config:
        if not config.is_file() or config.suffix != '.json':
            raise ValueError('expected a dedicated OpenCode config file')
        argv += ['--mount',
                 f'type=bind,source={config.resolve()},target=/config/opencode.json,readonly',
                 '--env', 'OPENCODE_CONFIG=/config/opencode.json']
    if control_socket:
        source = Path(control_socket)
        if not source.is_socket():
            raise ValueError('control socket does not exist')
        argv += ['--mount',
                 f'type=bind,source={source.resolve()},target=/run/cfubench/control.sock',
                 '--env', 'CFUBENCH_CONTROL_SOCK=/run/cfubench/control.sock']
    if llm_socket is not None:
        source = Path(llm_socket)
        if not source.is_socket():
            raise ValueError('LLM proxy socket does not exist')
        argv += ['--mount',
                 f'type=bind,source={source.resolve()},target=/run/cfubench/llm.sock']
    return argv + [image, '/opt/opencode']


def solve(root, instruction, *, binary, model, timeout, network, config,
          control_socket=None, client_path=None, platform_repo=None, image=None,
          plan_first=False, deadline=None, llm_socket=None, network_mode=None):
    container_name = None
    docker_cli = bool(image)
    if llm_socket is not None and not docker_cli:
        raise ValueError('closed-network LLM proxy requires a Docker --image sandbox')
    resolved_network_mode = network_mode or ('host' if network else 'none')
    def make_base_argv(*, plan_phase=False):
        nonlocal container_name
        control = None if plan_phase else control_socket
        client = None if plan_phase else client_path
        if docker_cli:
            # Each phase gets its own one-shot container so --rm cleanup cannot
            # race with the next phase's container name.
            container_name = f'cfubench-{Path(root).name}-{uuid4().hex[:8]}'
            command = docker_sandbox(
                root, binary, image=image, container_name=container_name,
                network=network, config=config, control_socket=control,
                read_only_work=plan_phase,
                llm_socket=llm_socket,
            )
        else:
            home = None
            if plan_first:
                home = root / 'home'
                home.mkdir(mode=0o700, parents=True, exist_ok=True)
            command = sandbox(
                root / 'work', binary, network=network, config=config,
                control_socket=control, client_path=client,
                platform_repo=platform_repo, home=home, read_only=plan_phase,
            )
        return command + ['run', '--standalone', '--format', 'json', '--auto',
                          '--model', model]

    start = time.monotonic()
    if deadline is None:
        deadline = start + timeout if timeout is not None else None
    status = 'agent_error'
    code = None
    plan_meta = {}
    session_id = None
    # Never inherit credentials, developer configuration, or the host's OpenCode server.
    with (root / 'events.jsonl').open('xb') as output, (root / 'stderr.log').open('xb') as err:
        try:
            env = _docker_env() if docker_cli else {'LANG': 'C.UTF-8'}
            events_path = root / 'events.jsonl'
            if plan_first:
                plan_start = time.monotonic()
                plan_limit = None if deadline is None else min(
                    PLAN_TIMEOUT_SECONDS, max(0.0, deadline - plan_start)
                )
                plan_exit = None
                if plan_limit is not None and plan_limit <= 0:
                    status = 'timeout'
                else:
                    plan_argv = make_base_argv(plan_phase=True) + [
                        '--agent', 'plan', PLAN_PHASE_PREFIX + instruction,
                    ]
                    try:
                        proc = subprocess.run(
                            plan_argv, stdin=subprocess.DEVNULL, stdout=output, stderr=err,
                            timeout=plan_limit, env=env,
                        )
                        plan_exit = proc.returncode
                        code = plan_exit
                    except subprocess.TimeoutExpired:
                        status = 'timeout'
                    output.flush()
                    err.flush()
                    plan_meta['elapsed_ms'] = round(1000 * (time.monotonic() - plan_start))
                    plan_meta['exit_code'] = plan_exit
                    plan_end = events_path.stat().st_size
                    if status != 'timeout':
                        sid, error_seen, oversized = _inspect_events(
                            events_path, 0, plan_end
                        )
                        if oversized:
                            status = 'oversized_event'
                        elif error_seen or plan_exit != 0:
                            status = 'agent_error'
                        elif sid is None:
                            status = 'agent_error'
                        else:
                            session_id = sid
                            status = 'completed'
                    plan_meta['status'] = status
                if status != 'completed':
                    plan_meta.setdefault('status', status)
                    plan_meta.setdefault('exit_code', plan_exit)
                    plan_meta.setdefault('elapsed_ms', round(
                        1000 * (time.monotonic() - plan_start)))
                else:
                    remaining = None if deadline is None else max(
                        0.0, deadline - time.monotonic())
                    if remaining is not None and remaining <= 0:
                        status = 'timeout'
                        code = None
                    else:
                        code = None
                        build_argv = make_base_argv(plan_phase=False) + [
                            '--agent', 'build', '--session', session_id,
                            BUILD_PHASE_PROMPT,
                        ]
                        try:
                            proc = subprocess.run(
                                build_argv, stdin=subprocess.DEVNULL, stdout=output,
                                stderr=err, timeout=remaining, env=env,
                            )
                            code = proc.returncode
                            if code == 0:
                                status = 'completed'
                            else:
                                status = 'agent_error'
                        except subprocess.TimeoutExpired:
                            status = 'timeout'
                        output.flush()
                        err.flush()
                        if status == 'completed':
                            _sid, error_seen, oversized = _inspect_events(
                                events_path, plan_end, None
                            )
                            if oversized:
                                status = 'oversized_event'
                            elif error_seen:
                                status = 'agent_error'
            else:
                argv = make_base_argv() + [instruction]
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    status = 'timeout'
                else:
                    proc = subprocess.run(
                        argv, stdin=subprocess.DEVNULL, stdout=output, stderr=err,
                        timeout=remaining if remaining is not None else timeout,
                        env=env,
                    )
                    code = proc.returncode
                    if code == 0:
                        status = 'completed'
        except subprocess.TimeoutExpired:
            status = 'timeout'
        finally:
            if container_name and code is None:
                _docker_remove(container_name)
    # Some clients emit provider errors in JSON while exiting successfully.
    if status == 'completed':
        _sid, error_seen, oversized = _inspect_events(root / 'events.jsonl', 0, None)
        if oversized:
            status = 'oversized_event'
        elif error_seen:
            status = 'agent_error'
    web_tools = _web_tools_used(root / 'events.jsonl')
    taint_reasons = []
    if resolved_network_mode == 'host':
        taint_reasons.append('open_network')
    if web_tools:
        taint_reasons.append('web_tool_used')
    record = {'status': status, 'exit_code': code,
              'elapsed_ms': round(1000 * (time.monotonic() - start)),
              'network_mode': resolved_network_mode,
              'web_tools_used': web_tools,
              'taint_reasons': taint_reasons,
              'tainted': bool(taint_reasons)}
    if plan_first:
        record['plan_first'] = True
        record['plan_status'] = plan_meta.get('status')
        record['plan_exit_code'] = plan_meta.get('exit_code')
        record['plan_elapsed_ms'] = plan_meta.get('elapsed_ms')
        if session_id is not None:
            record['plan_session_id'] = session_id
    runs.publish(root / 'agent.json', record)
    if status != 'completed':
        raise ValueError(f'OpenCode {status}; inspect private logs in {root}')
