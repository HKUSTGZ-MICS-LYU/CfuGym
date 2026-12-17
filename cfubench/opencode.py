"""Run a standalone OpenCode CLI in a minimal Linux mount/PID namespace."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from uuid import uuid4

from . import runs


DOCKER_ENV_KEYS = (
    'PATH', 'HOME', 'DOCKER_HOST', 'DOCKER_CONTEXT', 'DOCKER_CONFIG',
    'DOCKER_TLS_VERIFY', 'DOCKER_CERT_PATH', 'XDG_RUNTIME_DIR',
)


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
                   control_socket=None):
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
        '--mount', f'type=bind,source={work},target=/work',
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
    return argv + [image, '/opt/opencode']


def solve(root, instruction, *, binary, model, timeout, network, config,
          control_socket=None, client_path=None, platform_repo=None, image=None):
    container_name = None
    if image:
        container_name = f'cfubench-{Path(root).name}-{uuid4().hex[:8]}'
        command = docker_sandbox(root, binary, image=image, container_name=container_name,
                                 network=network, config=config, control_socket=control_socket)
    else:
        command = sandbox(root / 'work', binary, network=network, config=config,
                          control_socket=control_socket, client_path=client_path,
                          platform_repo=platform_repo)
    argv = command + ['run', '--standalone', '--format', 'json', '--auto', '--model', model, instruction]
    start = time.monotonic()
    status = 'agent_error'
    code = None
    docker_cli = bool(image)
    # Never inherit credentials, developer configuration, or the host's OpenCode server.
    with (root / 'events.jsonl').open('xb') as output, (root / 'stderr.log').open('xb') as err:
        try:
            proc = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=output, stderr=err,
                                  timeout=timeout,
                                  env=_docker_env() if docker_cli else {'LANG': 'C.UTF-8'})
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
