"""Local Embench co-design pilot and host reference checks."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
import tempfile
import time
from uuid import uuid4

from . import broker, codex, egress_proxy, embench, llm_config, llm_proxy, opencode, platform_snapshot, runs


def _add_agent_args(cmd):
    cmd.add_argument('--agent', choices=('opencode', 'codex'), default='opencode')
    cmd.add_argument('--opencode-bin', default='opencode')
    cmd.add_argument(
        '--codex-bin', default='codex',
        help='Codex executable, wrapper script, or shell alias name (e.g. codexp)',
    )
    cmd.add_argument(
        '--codex-home', type=Path, default=None,
        help='host CODEX_HOME holding auth.json for host-login mode (default: alias/$CODEX_HOME/~/.codex)',
    )
    cmd.add_argument(
        '--codex-profile', default=None,
        help='optional Codex profile name (-p); stages <profile>.config.toml in host-login mode',
    )
    cmd.add_argument(
        '--codex-copy-config', action='store_true',
        help='opt-in: copy config.toml from CODEX_HOME in host-login mode (e.g. custom provider aliases)',
    )
    cmd.add_argument(
        '--codex-args', default=None,
        help='extra arguments passed to `codex exec` (parsed with shlex.split, no shell)',
    )
    cmd.add_argument(
        '--auth-mode', choices=('proxy', 'host-login'), default=None,
        help='authentication mode: proxy (--llm-config) or host-login (Codex auth.json)',
    )
    cmd.add_argument(
        '--egress-allow', default=None,
        help='comma-separated extra domains allowed by the host CONNECT proxy in codex host-login --image mode',
    )
    cmd.add_argument('--plan-first', action='store_true',
                     help='run an OpenCode Plan-agent round before the Build-agent implementation')


def parser():
    cli = argparse.ArgumentParser(prog='cfubench', description=__doc__)
    sub = cli.add_subparsers(dest='command', required=True)
    host = sub.add_parser('host-check', help='check native references, not CFU performance')
    host.add_argument('--suite', choices=('tflm', 'pqclean', 'all'), default='all')
    list_cmd = sub.add_parser('list', help='list Embench tasks and available presets (including TFLM)')
    list_cmd.add_argument('--preset', choices=tuple(embench.PRESETS), default=None,
                          help='list one benchmark preset instead of the full suite')
    for action in ('prepare', 'run', 'run-and-grade'):
        help_text = {
            'prepare': 'prepare an editable task',
            'run': 'run OpenCode and seal the submission; no host grading',
            'run-and-grade': 'run OpenCode, seal and grade in a Zone B container',
        }[action]
        cmd = sub.add_parser(action, help=help_text)
        cmd.add_argument('--task', required=True, choices=embench.ALL_TASKS)
        cmd.add_argument('--hw-lang', choices=embench.LANGUAGES, default='spinal')
        cmd.add_argument('--cost-backend', choices=embench.BACKENDS, default='yosys')
        cmd.add_argument('--fpga-part', default=embench.Task.fpga_part)
        cmd.add_argument('--target-frequency-mhz', type=float, default=embench.Task.target_frequency_mhz)
        cmd.add_argument('--max-yosys-cells', type=int, default=embench.Task.max_yosys_cells)
        cmd.add_argument('--eda-timeout', type=int, default=embench.Task.eda_timeout)
        cmd.add_argument('--vivado-threads', type=int, default=embench.Task.vivado_threads)
        cmd.add_argument('--run-id', default=None)
        cmd.add_argument('--prompt-file', type=Path, help='extra UTF-8 solver instructions')
        if action in ('run', 'run-and-grade'):
            _add_agent_args(cmd)
            cmd.add_argument('--model', default=None, help='model id (provider/model for OpenCode --config; optional for Codex host-login)')
            cmd.add_argument('--config', type=Path, help='dedicated solver-visible OpenCode JSON config')
            cmd.add_argument('--llm-config', default=None,
                             help='host-only original-style LLM config: name under agents/llm_configs or JSON path')
            cmd.add_argument('--max-llm-calls', type=int, default=embench.DEFAULT_MAX_LLM_CALLS,
                             help='host proxy call limit (0 = unlimited; default: 500)')
            cmd.add_argument('--max-total-tokens', type=int, default=embench.DEFAULT_MAX_TOTAL_TOKENS,
                             help='host proxy total-token limit (0 = unlimited; default: 20000000)')
            cmd.add_argument('--allow-network', action='store_true', help='share host network (open track only)')
            cmd.add_argument('--timeout', type=int, default=embench.DEFAULT_SOLVE_TIMEOUT,
                             help='solve budget in seconds (default: 3600)')
            cmd.add_argument(
                '--image', required=(action == 'run-and-grade'),
                help=('immutable solver image for solving and Zone B grading'
                      if action == 'run-and-grade'
                      else 'run OpenCode inside this immutable P2 solver image (default: bwrap)'))
        if action == 'run-and-grade':
            cmd.add_argument('--grade-timeout', type=int, default=embench.DEFAULT_GRADE_TIMEOUT,
                             help='total wall-clock limit for the Zone B grading container')
            cmd.add_argument('--isolated-sim', action=argparse.BooleanOptionalAction, default=None,
                             help='release the sbt lock before simulation (pilot default: enabled)')
            cmd.add_argument('--sim-slots', type=int, help='concurrent simulator slots per checkout (1..16)')
            cmd.add_argument('--sim-wall-seconds', type=int, help='watchdog for the isolated JVM only')
            cmd.add_argument('--vivado-slots', type=int, help='concurrent Vivado runs per checkout (1..16)')
            cmd.add_argument('--allow-platform-drift', action='store_true',
                             help='local debugging only: grade despite a changed platform snapshot')
    bench = sub.add_parser(
        'benchmark', help='run a benchmark preset in parallel with live progress and a summary'
    )
    selection = bench.add_mutually_exclusive_group()
    selection.add_argument('--preset', choices=tuple(embench.PRESETS), default=None,
                           help='benchmark preset (default: mini)')
    selection.add_argument('--tasks', default=None,
                           help='comma-separated task names (overrides the preset)')
    bench.add_argument('--jobs', type=int, default=1,
                       help='maximum concurrent solver/grader jobs (1..64; default 1)')
    bench.add_argument('--repeats', type=int, default=1,
                       help='independent repeats per task (default 1)')
    bench.add_argument('--batch-id', default=None,
                       help='explicit batch ID (default auto bench-<UTC timestamp>-<4hex>)')
    bench.add_argument('--keep-scratch', action='store_true',
                       help='keep scratch/, home/ and Yosys evaluation workspaces')
    bench.add_argument('--no-progress', action='store_true',
                       help='disable tqdm dynamic progress (plain stderr lines)')
    bench.add_argument('--hw-lang', choices=embench.LANGUAGES, default='spinal')
    bench.add_argument('--cost-backend', choices=embench.BACKENDS, default='yosys')
    bench.add_argument('--fpga-part', default=embench.Task.fpga_part)
    bench.add_argument('--target-frequency-mhz', type=float, default=embench.Task.target_frequency_mhz)
    bench.add_argument('--max-yosys-cells', type=int, default=embench.Task.max_yosys_cells)
    bench.add_argument('--eda-timeout', type=int, default=embench.Task.eda_timeout)
    bench.add_argument('--vivado-threads', type=int, default=embench.Task.vivado_threads)
    bench.add_argument('--prompt-file', type=Path, help='extra UTF-8 solver instructions')
    _add_agent_args(bench)
    bench.add_argument('--model', default=None, help='model id (provider/model for OpenCode --config; optional for Codex host-login)')
    bench.add_argument('--config', type=Path, help='dedicated solver-visible OpenCode JSON config')
    bench.add_argument('--llm-config', default=None,
                       help='host-only original-style LLM config: name under agents/llm_configs or JSON path')
    bench.add_argument('--max-llm-calls', type=int, default=embench.DEFAULT_MAX_LLM_CALLS,
                       help='per-job host proxy call limit (0 = unlimited; default: 500)')
    bench.add_argument('--max-total-tokens', type=int, default=embench.DEFAULT_MAX_TOTAL_TOKENS,
                       help='per-job host proxy total-token limit (0 = unlimited; default: 20000000)')
    bench.add_argument('--allow-network', action='store_true', help='share host network (open track only)')
    bench.add_argument('--timeout', type=int, default=embench.DEFAULT_SOLVE_TIMEOUT,
                       help='per-job solver budget in seconds (default: 3600)')
    bench.add_argument('--image', default='cfubench/solver:p2',
                       help='solver and Zone B grading image (default: cfubench/solver:p2)')
    bench.add_argument('--grade-timeout', type=int, default=embench.DEFAULT_GRADE_TIMEOUT,
                       help='per-job Zone B grading wall-clock limit (default: 1800)')
    bench.add_argument('--vivado-slots', type=int, help='concurrent Vivado runs per checkout (1..16)')
    bench.add_argument('--allow-platform-drift', action='store_true',
                       help='local debugging only: allow a changed platform snapshot')
    baseline = sub.add_parser(
        'check-baseline', help='run no-LLM reference build and simulation checks'
    )
    baseline_selection = baseline.add_mutually_exclusive_group()
    baseline_selection.add_argument('--preset', choices=tuple(embench.PRESETS), default=None,
                                    help='benchmark preset (default: mini)')
    baseline_selection.add_argument('--tasks', default=None,
                                    help='comma-separated task names (overrides the preset)')
    baseline.add_argument('--batch-id', default=None,
                          help='explicit baseline batch ID')
    baseline.add_argument('--hw-lang', choices=embench.LANGUAGES, default='verilog')
    baseline.add_argument('--cost-backend', choices=embench.BACKENDS, default='yosys')
    baseline.add_argument('--fpga-part', default=embench.Task.fpga_part)
    baseline.add_argument('--target-frequency-mhz', type=float, default=embench.Task.target_frequency_mhz)
    baseline.add_argument('--max-yosys-cells', type=int, default=embench.Task.max_yosys_cells)
    baseline.add_argument('--eda-timeout', type=int, default=embench.Task.eda_timeout)
    baseline.add_argument('--vivado-threads', type=int, default=embench.Task.vivado_threads)
    baseline.add_argument('--image', default='cfubench/solver:p2',
                          help='toolchain image for the reference worker (default: cfubench/solver:p2)')
    baseline.add_argument('--timeout', type=int, default=600,
                          help='per-reference-step timeout in seconds (default 600)')
    cmd = sub.add_parser('repair', help='opt-in multi-round repair/optimize track with bounded J feedback')
    cmd.add_argument('--task', required=True, choices=embench.ALL_TASKS)
    cmd.add_argument('--hw-lang', choices=embench.LANGUAGES, default='spinal')
    cmd.add_argument('--cost-backend', choices=embench.BACKENDS, default='yosys')
    cmd.add_argument('--fpga-part', default=embench.Task.fpga_part)
    cmd.add_argument('--target-frequency-mhz', type=float, default=embench.Task.target_frequency_mhz)
    cmd.add_argument('--max-yosys-cells', type=int, default=embench.Task.max_yosys_cells)
    cmd.add_argument('--eda-timeout', type=int, default=embench.Task.eda_timeout)
    cmd.add_argument('--vivado-threads', type=int, default=embench.Task.vivado_threads)
    cmd.add_argument('--run-id', default=None, help='track ID (default: generated)')
    cmd.add_argument('--prompt-file', type=Path, help='extra UTF-8 solver instructions')
    _add_agent_args(cmd)
    cmd.add_argument('--model', default=None, help='model id (provider/model for OpenCode --config; optional for Codex host-login)')
    cmd.add_argument('--config', type=Path, help='dedicated solver-visible OpenCode JSON config')
    cmd.add_argument('--llm-config', default=None,
                     help='host-only original-style LLM config: name under agents/llm_configs or JSON path')
    cmd.add_argument('--max-llm-calls', type=int, default=embench.DEFAULT_MAX_LLM_CALLS,
                     help='track-wide host proxy call limit (0 = unlimited; default: 500)')
    cmd.add_argument('--max-total-tokens', type=int, default=embench.DEFAULT_MAX_TOTAL_TOKENS,
                     help='track-wide host proxy total-token limit (0 = unlimited; default: 20000000)')
    cmd.add_argument('--allow-network', action='store_true', help='share host network (open track only)')
    cmd.add_argument('--timeout', type=int, default=embench.DEFAULT_SOLVE_TIMEOUT,
                     help='per-round solve budget in seconds (default: 3600)')
    cmd.add_argument('--image', required=True, help='immutable solver image for both solving and Zone B grading')
    cmd.add_argument('--grade-timeout', type=int, default=embench.DEFAULT_GRADE_TIMEOUT,
                     help='total wall-clock limit for each Zone B grading container (default: 1800)')
    cmd.add_argument('--mode', choices=('repair', 'optimize'), default='repair',
                     help='repair stops on a pass; optimize continues to max rounds')
    cmd.add_argument('--max-rounds', type=int, default=3, help='maximum sealed rounds')
    cmd.add_argument('--select', choices=('best', 'last'), default='best',
                     help='final round selection rule')
    cmd.add_argument('--seed-from', choices=('best', 'last'), default='best',
                     help='candidate carried into the next round')
    cmd.add_argument('--keep-rounds', type=int, default=2,
                     help='number of recent round roots to keep; scratch/home are always pruned')
    for action, help_text in [('submit', 'seal a manually edited workspace'),
                              ('check', 'validate a sealed submission without running candidate code'),
                              ('grade', 'compile, simulate and estimate cost in a trusted environment')]:
        cmd = sub.add_parser(action, help=help_text)
        cmd.add_argument('run_id')
        if action == 'grade':
            executor = cmd.add_mutually_exclusive_group(required=True)
            executor.add_argument('--trusted-local', action='store_true',
                                  help='execute reviewed candidate code on this worker, outside the solver sandbox')
            executor.add_argument('--image', help='run grading in a read-only Zone B container from this image')
            cmd.add_argument('--grade-timeout', type=int, default=embench.DEFAULT_GRADE_TIMEOUT,
                             help='total wall-clock limit for the Zone B grading container')
            cmd.add_argument('--isolated-sim', action=argparse.BooleanOptionalAction, default=None,
                             help='release the sbt lock before simulation (pilot default: enabled)')
            cmd.add_argument('--sim-slots', type=int, help='concurrent simulator slots per checkout (1..16)')
            cmd.add_argument('--sim-wall-seconds', type=int, help='watchdog for the isolated JVM only')
            cmd.add_argument('--vivado-slots', type=int, help='concurrent Vivado runs per checkout (1..16)')
            cmd.add_argument('--allow-platform-drift', action='store_true',
                             help='local debugging only: grade despite a changed platform snapshot')
    return cli


def _write_private_json(path: Path, value: dict) -> None:
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as handle:
        json.dump(value, handle, sort_keys=True, indent=2)
        handle.write('\n')


def _validate_codex_args(args):
    """Validate Codex-specific CLI flags and resolve the executable/alias."""
    if getattr(args, 'plan_first', False):
        raise ValueError('--plan-first is only supported for --agent opencode')
    if getattr(args, 'config', None) is not None:
        raise ValueError(
            '--config is OpenCode-specific; for Codex use --llm-config, '
            '--codex-profile, --codex-copy-config, or --codex-args'
        )
    extra = codex.parse_extra_args(getattr(args, 'codex_args', None))
    spec = codex.resolve_codex_spec(getattr(args, 'codex_bin', 'codex'), extra_args=extra)
    return spec


def _effective_auth_mode(args) -> str:
    agent = getattr(args, 'agent', 'opencode')
    explicit = getattr(args, 'auth_mode', None)
    if args.llm_config:
        if explicit == 'host-login':
            raise ValueError('--auth-mode host-login cannot be combined with --llm-config')
        return 'proxy'
    if explicit == 'proxy':
        raise ValueError('--auth-mode proxy requires --llm-config')
    if explicit == 'host-login':
        if agent != 'codex':
            raise ValueError('--auth-mode host-login is currently supported only for --agent codex')
        return 'host_login'
    if agent == 'codex':
        return 'host_login'
    return 'direct'


def run_with_proxy(root: Path, instruction: str, args, cfg: dict, control=None,
                   platform_repo=None, image=None) -> None:
    """Run OpenCode or Codex against a loopback proxy that owns the upstream API key."""
    agent_name = getattr(args, 'agent', 'opencode')
    token = secrets.token_urlsafe(24)
    closed_network = not bool(args.allow_network)
    if closed_network and not image:
        raise ValueError(
            '--llm-config in closed-network mode requires --image '
            '(Docker --network none); pass --allow-network for open-track'
        )
    timeout_s = float(getattr(args, "timeout", 0) or 0)
    start_mono = time.monotonic()
    deadline = start_mono + timeout_s if timeout_s > 0 else None
    budget = llm_proxy.BudgetPolicy(
        max_llm_calls=args.max_llm_calls,
        max_total_tokens=args.max_total_tokens,
        timeout_s=timeout_s,
        start_monotonic=start_mono if timeout_s > 0 else None,
        deadline_monotonic=deadline,
    )
    temp_dir = None
    llm_socket = None
    if closed_network:
        temp_dir = Path(tempfile.mkdtemp(prefix="cfu-llm-", dir="/tmp"))
        llm_socket = temp_dir / "p.sock"
        proxy = llm_proxy.LlmProxy(
            llm_cfg=cfg, budget=budget, listen_sock=llm_socket, client_token=token
        )
    else:
        proxy = llm_proxy.LlmProxy(
            llm_cfg=cfg, budget=budget, listen_tcp=('127.0.0.1', 0),
            client_token=token
        )
    try:
        with proxy:
            port = llm_config.LLM_RELAY_PORT if closed_network else proxy.bound_address[1]
            exhausted_event = getattr(proxy, 'exhausted_event', None)
            stop_requested = (
                exhausted_event.is_set
                if exhausted_event is not None
                else (lambda: bool(proxy.snapshot_usage().budget_exhausted))
            )
            try:
                if agent_name == 'codex':
                    spec = _validate_codex_args(args)
                    proxy_toml = codex.proxy_config_toml(
                        port=port,
                        model=cfg['model'],
                        wire_api=str(cfg.get('api_mode') or 'responses'),
                    )
                    codex.solve(
                        root, instruction,
                        spec=spec,
                        model=cfg['model'],
                        timeout=args.timeout,
                        network=args.allow_network,
                        auth_mode='proxy',
                        proxy_config_text=proxy_toml,
                        proxy_token=token,
                        control_socket=control.socket_path if control else None,
                        client_path=control.client_path if control else None,
                        platform_repo=platform_repo,
                        image=image,
                        deadline=deadline,
                        llm_socket=llm_socket,
                        network_mode='host' if args.allow_network else 'proxy_only',
                        max_continuations=opencode.DEFAULT_MAX_CONTINUATIONS,
                        max_llm_calls=args.max_llm_calls,
                        max_total_tokens=args.max_total_tokens,
                        stop_requested=stop_requested,
                        check_ready=control.preview_ready if control else None,
                    )
                else:
                    config_path = root / 'opencode-proxy.json'
                    _write_private_json(config_path, llm_config.opencode_config(
                        port=port, model=cfg['model'], token=token))
                    opencode.solve(root, instruction, binary=args.opencode_bin,
                                   model='cfubench/target', timeout=args.timeout,
                                   config=config_path, network=args.allow_network,
                                   control_socket=control.socket_path if control else None,
                                   client_path=control.client_path if control else None,
                                   platform_repo=platform_repo, image=image,
                                   plan_first=bool(getattr(args, 'plan_first', False)),
                                   deadline=deadline,
                                   llm_socket=llm_socket,
                                   network_mode='host' if args.allow_network else 'proxy_only',
                                   max_continuations=opencode.DEFAULT_MAX_CONTINUATIONS,
                                   stop_requested=stop_requested,
                                   check_ready=control.preview_ready if control else None)
            except Exception as exc:
                usage = proxy.snapshot_usage()
                if usage.budget_exhausted:
                    raise RuntimeError(f'LLM budget exhausted: {usage.exhausted_reason}') from exc
                raise
            finally:
                runs.publish(root / 'llm_usage.json', {
                    'config': llm_config.describe(cfg, args.llm_config),
                    'usage': asdict(proxy.snapshot_usage()),
                    'budget': {'max_llm_calls': args.max_llm_calls,
                               'max_total_tokens': args.max_total_tokens},
                    'network_mode': 'host' if args.allow_network else 'proxy_only',
                })
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


def run_managed(root: Path, instruction: str, args, cfg=None, platform_repo=None, image=None) -> None:
    """Run an agent with both the explicit check/submit endpoint and optional proxy."""
    with broker.ControlBroker(root, timeout_s=getattr(args, 'timeout', None)) as control:
        if cfg is not None:
            run_with_proxy(root, instruction, args, cfg, control=control,
                           platform_repo=platform_repo, image=image)
        elif getattr(args, 'agent', 'opencode') == 'codex':
            spec = _validate_codex_args(args)
            if args.allow_network:
                codex.solve(
                    root, instruction,
                    spec=spec,
                    model=args.model,
                    timeout=args.timeout,
                    network=True,
                    auth_mode='host_login',
                    codex_home=getattr(args, 'codex_home', None),
                    profile=getattr(args, 'codex_profile', None),
                    copy_config=bool(getattr(args, 'codex_copy_config', False)),
                    control_socket=control.socket_path,
                    client_path=control.client_path,
                    platform_repo=platform_repo,
                    image=image,
                    network_mode='host',
                    max_continuations=opencode.DEFAULT_MAX_CONTINUATIONS,
                    max_llm_calls=args.max_llm_calls,
                    max_total_tokens=args.max_total_tokens,
                    check_ready=control.preview_ready,
                )
            else:
                if not image:
                    raise ValueError(
                        'codex host-login mode requires --image (Docker --network none with '
                        'host egress allowlist proxy) or --allow-network (open track)'
                    )
                extra_hosts = egress_proxy.parse_allowlist(getattr(args, 'egress_allow', None))
                allowed_hosts = tuple(dict.fromkeys((*egress_proxy.DEFAULT_CODEX_ALLOWED_HOSTS, *extra_hosts)))
                temp_dir = Path(tempfile.mkdtemp(prefix='cfu-egr-', dir='/tmp'))
                egress_sock = temp_dir / 'p.sock'
                proxy = egress_proxy.EgressProxy(
                    listen_sock=egress_sock,
                    allowed_hosts=allowed_hosts,
                )
                try:
                    with proxy:
                        codex.solve(
                            root, instruction,
                            spec=spec,
                            model=args.model,
                            timeout=args.timeout,
                            network=False,
                            auth_mode='host_login',
                            codex_home=getattr(args, 'codex_home', None),
                            profile=getattr(args, 'codex_profile', None),
                            copy_config=bool(getattr(args, 'codex_copy_config', False)),
                            control_socket=control.socket_path,
                            client_path=control.client_path,
                            platform_repo=platform_repo,
                            image=image,
                            llm_socket=egress_sock,
                            egress_proxy_url=f'http://127.0.0.1:{llm_config.LLM_RELAY_PORT}',
                            network_mode='egress_allowlist',
                            max_continuations=opencode.DEFAULT_MAX_CONTINUATIONS,
                            max_llm_calls=args.max_llm_calls,
                            max_total_tokens=args.max_total_tokens,
                            check_ready=control.preview_ready,
                        )
                finally:
                    try:
                        runs.publish(root / 'egress_audit.json', proxy.snapshot_audit())
                    except (OSError, FileExistsError):
                        pass
                    shutil.rmtree(temp_dir, ignore_errors=True)
        else:
            opencode.solve(root, instruction, binary=args.opencode_bin, model=args.model,
                           timeout=args.timeout, config=args.config, network=args.allow_network,
                           control_socket=control.socket_path, client_path=control.client_path,
                           platform_repo=platform_repo, image=image,
                           plan_first=bool(getattr(args, 'plan_first', False)),
                           network_mode='host' if args.allow_network else 'none',
                           max_continuations=opencode.DEFAULT_MAX_CONTINUATIONS,
                           check_ready=control.preview_ready)


def _read_json_object(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _soft_landing_trigger(root: Path, exc: Exception | None = None):
    """Classify a solve that ran out of its wall-clock or token/call budget."""
    agent = _read_json_object(Path(root) / 'agent.json')
    usage_record = _read_json_object(Path(root) / 'llm_usage.json')
    usage = usage_record.get('usage')
    if not isinstance(usage, dict):
        usage = usage_record
    if (usage.get('budget_exhausted') is True
            or agent.get('status') == 'budget_exhausted'
            or agent.get('continuation_stop_reason') == 'budget_exhausted'):
        return 'budget_exhausted'
    if agent.get('status') == 'timeout' or agent.get('continuation_stop_reason') == 'timeout':
        return 'timeout'
    if exc is not None:
        text = str(exc).lower()
        if 'llm budget exhausted' in text or 'budget_exhausted' in text or 'out of tokens' in text:
            return 'budget_exhausted'
        if 'timeout' in text or 'timed out' in text:
            return 'timeout'
    return None


def _soft_landing_provenance(trigger: str, *, forced_grade: bool) -> dict:
    provenance = {'grade_trigger': trigger}
    if trigger == 'budget_exhausted':
        provenance['budget_exhausted'] = True
    if forced_grade:
        provenance['forced_grade'] = True
    return provenance


def _grade_environment_values(args):
    enabled = os.getenv('CFU_ISOLATED_SIM', '1') if args.isolated_sim is None else str(int(args.isolated_sim))
    if enabled not in ('0', '1'):
        raise ValueError('CFU_ISOLATED_SIM must be 0 or 1')
    if enabled == '0' and (args.sim_slots is not None or args.sim_wall_seconds is not None):
        raise ValueError('simulation slot and watchdog flags require isolated simulation')
    return {'CFU_ISOLATED_SIM': enabled, 'CFU_SIM_SLOTS': args.sim_slots,
            'CFU_SIM_WALL_SECONDS': args.sim_wall_seconds, 'CFU_VIVADO_SLOTS': args.vivado_slots}


@contextmanager
def grade_environment(args):
    """Map this CLI invocation to the shared worker protocol, including legacy tools."""
    if args.command not in ('grade', 'run-and-grade'):
        yield
        return
    options = _grade_environment_values(args)
    previous = {key: os.getenv(key) for key, value in options.items() if value is not None}
    try:
        os.environ.update({key: str(options[key]) for key in previous})
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def dispatch(args):
    if args.command == 'host-check':
        from . import host_checks
        return host_checks.run(args.suite)
    if args.command == 'list':
        embench.check_suite()
        result = {'languages': embench.LANGUAGES, 'backends': embench.BACKENDS}
        if args.preset is not None:
            result.update({
                'preset': args.preset,
                'tasks': list(embench.preset_tasks(args.preset)),
                'weights': embench.preset_weights(args.preset),
            })
            return result
        result.update({
            'tasks': embench.TASKS,
            'presets': {
                name: {
                    'tasks': list(embench.preset_tasks(name)),
                    'weights': embench.preset_weights(name),
                }
                for name in embench.PRESETS
            },
        })
        return result
    if args.command == 'repair':
        from . import repair
        return repair.dispatch(args, run_agent=run_managed)
    if args.command == 'benchmark':
        from . import benchmark
        return benchmark.dispatch(args)
    if args.command == 'check-baseline':
        from . import baseline
        return baseline.dispatch(args)
    run_id = args.run_id or uuid4().hex
    root = runs.run_dir(run_id)
    soft_trigger = None
    forced_grade = False
    provenance = None
    if args.command in ('prepare', 'run', 'run-and-grade'):
        task = embench.Task(args.task, args.hw_lang, args.cost_backend, fpga_part=args.fpga_part,
                            target_frequency_mhz=args.target_frequency_mhz, max_yosys_cells=args.max_yosys_cells,
                            eda_timeout=args.eda_timeout, vivado_threads=args.vivado_threads)
        extra = args.prompt_file.read_text(encoding='utf-8') if args.prompt_file else ''
        image = getattr(args, 'image', None)
        recipe = None
        if args.command in ('run', 'run-and-grade'):
            if args.command == 'run-and-grade':
                if not image:
                    raise ValueError('run-and-grade requires --image')
                if (isinstance(args.grade_timeout, bool)
                        or not isinstance(args.grade_timeout, int)
                        or args.grade_timeout <= 0):
                    raise ValueError('grade timeout must be a positive integer')
                _grade_environment_values(args)
            if args.timeout < 1:
                raise ValueError('timeout must be positive')
            if args.max_llm_calls < 0 or args.max_total_tokens < 0:
                raise ValueError('LLM budget limits must be non-negative')
            auth_mode = _effective_auth_mode(args)
            codex_spec = _validate_codex_args(args) if args.agent == 'codex' else None
            if args.llm_config:
                if args.config or args.model:
                    raise ValueError('--llm-config cannot be combined with --config or --model')
                if not args.allow_network and not getattr(args, 'image', None):
                    raise ValueError(
                        '--llm-config in closed-network mode requires --image '
                        '(Docker --network none); pass --allow-network for open-track'
                    )
                cfg = llm_config.load_config(Path(__file__).resolve().parents[1], args.llm_config)
                if not cfg.get('model'):
                    raise ValueError('LLM config has no model')
                recipe = {'name': args.agent, 'model': cfg['model'], 'timeout': args.timeout,
                          'network': args.allow_network,
                          'network_mode': 'host' if args.allow_network else 'proxy_only',
                          'network_track': 'open' if args.allow_network else 'closed',
                          'auth_mode': auth_mode,
                          'custom_config': False,
                          'plan_first': bool(getattr(args, 'plan_first', False)),
                          'llm_config': llm_config.describe(cfg, args.llm_config),
                          'budget': {'max_llm_calls': args.max_llm_calls,
                                     'max_total_tokens': args.max_total_tokens}}
                if codex_spec is not None:
                    recipe['codex'] = codex.describe_spec(codex_spec)
            elif args.agent == 'codex':
                if not args.allow_network and not getattr(args, 'image', None):
                    raise ValueError(
                        'codex host-login mode requires --image (Docker --network none with '
                        'host egress allowlist proxy) or --allow-network (open track)'
                    )
                egress_proxy.parse_allowlist(getattr(args, 'egress_allow', None))
                # Fail early if auth.json is missing before preparing/launching Docker.
                source_home = codex.default_codex_home(codex_spec, getattr(args, 'codex_home', None))
                if not (source_home / 'auth.json').is_file():
                    raise ValueError(
                        f'codex auth.json not found at {source_home / "auth.json"}; '
                        'run `codex login` first or pass --codex-home <dir>'
                    )
                effective_model = args.model or codex_spec.alias_model or 'default'
                effective_profile = getattr(args, 'codex_profile', None) or codex_spec.alias_profile
                recipe = {'name': 'codex', 'model': effective_model, 'timeout': args.timeout,
                          'network': args.allow_network,
                          'network_mode': 'host' if args.allow_network else 'egress_allowlist',
                          'network_track': 'open' if args.allow_network else 'closed',
                          'auth_mode': 'host_login',
                          'custom_config': bool(getattr(args, 'codex_copy_config', False) or effective_profile),
                          'plan_first': False,
                          'budget': {'max_llm_calls': args.max_llm_calls,
                                     'max_total_tokens': args.max_total_tokens},
                          'codex': codex.describe_spec(codex_spec)}
            else:
                if not embench.llm_budget_flags_are_default(args):
                    raise ValueError('LLM budget flags require --llm-config')
                if not args.model or '/' not in args.model or args.model.startswith('-'):
                    raise ValueError('expected provider/model, or use --llm-config')
                recipe = {'name': args.agent, 'model': args.model, 'timeout': args.timeout,
                          'network': args.allow_network,
                          'network_mode': 'host' if args.allow_network else 'none',
                          'network_track': 'open' if args.allow_network else 'closed',
                          'custom_config': bool(args.config),
                          'plan_first': bool(getattr(args, 'plan_first', False))}
            extra += llm_proxy.format_budget_instruction(
                timeout_s=args.timeout,
                max_llm_calls=args.max_llm_calls if args.llm_config else None,
                max_total_tokens=args.max_total_tokens if args.llm_config else None,
            )
        platform_obj = None
        platform_info = None
        image_id = None
        runtime_image = image
        if args.command in ('prepare', 'run', 'run-and-grade'):
            platform_obj = platform_snapshot.ensure_snapshot()
            platform_info = {'manifest_digest': platform_obj.digest}
            if image:
                image_platform_digest = (
                    None
                    if args.command == 'run-and-grade'
                    and getattr(args, 'allow_platform_drift', False)
                    else platform_obj.digest
                )
                image_id = opencode.docker_image_digest(
                    image, platform_digest=image_platform_digest
                )
                platform_info['image_digest'] = image_id
                runtime_image = image_id
        scratch = '/scratch' if image else '/tmp'
        self_test = (
            f'Run `selftest --task {task.name} --hw-lang {task.hw_lang} '
            f'--frequency-mhz {task.target_frequency_mhz:g}` in the sandbox for a public '
            'compile/simulation check (it uses a public verifier stub and is not official grading). '
            'Use `--mode sw` for fast compile/link checks, `--mode unit --test '
            '/scratch/dev_tests/<name>.c [--link-workload]` for fast scalar-vs-CFU unit simulation, '
            '`--mode hw [--with-yosys]` for hardware/Yosys cell estimates, and `--mode full` '
            '(default) for the public Embench smoke test. Put self-tests under '
            '/scratch/dev_tests; /scratch is never part of the submission or official grading. '
            if image else None
        )
        root, instruction = runs.prepare(task, run_id, extra=extra, recipe=recipe,
                                         platform=platform_info, scratch=scratch,
                                         self_test=self_test)
        if args.command == 'prepare':
            return {'run_id': run_id, 'instruction': instruction, 'workspace': str(root / 'work')}
        label = 'Codex' if getattr(args, 'agent', 'opencode') == 'codex' else 'OpenCode'
        print(f'{label} run: {run_id}', file=sys.stderr, flush=True)
        try:
            run_managed(root, instruction, args, cfg if args.llm_config else None,
                        platform_repo=platform_obj.root, image=runtime_image)
        except (ValueError, RuntimeError) as exc:
            if args.command != 'run-and-grade':
                raise
            soft_trigger = _soft_landing_trigger(root, exc)
            if soft_trigger is None:
                raise
        if args.command == 'run-and-grade' and soft_trigger is None:
            soft_trigger = _soft_landing_trigger(root)
    if args.command in ('run', 'run-and-grade', 'submit'):
        had_submission = (root / 'submission.json').exists()
        if args.command in ('run', 'run-and-grade') and had_submission:
            receipt = runs.replay(root)[1]
        else:
            try:
                receipt = runs.seal(
                    root, require_agent=not (soft_trigger is not None and args.command == 'run-and-grade')
                )
            except ValueError as exc:
                if soft_trigger is not None and args.command == 'run-and-grade':
                    raise ValueError(
                        f'soft landing seal failed after {soft_trigger}: {exc}'
                    ) from exc
                raise
            forced_grade = bool(
                soft_trigger is not None
                and args.command == 'run-and-grade'
                and not had_submission
            )
        if soft_trigger is not None and args.command == 'run-and-grade':
            provenance = _soft_landing_provenance(soft_trigger, forced_grade=forced_grade)
        if args.command != 'run-and-grade':
            return {'run_id': run_id, 'status': 'sealed', 'candidate_digest': receipt['candidate_digest']}
    from . import grading
    if args.command == 'run-and-grade':
        from . import docker_grade
        grade_kwargs = {
            'image': runtime_image or args.image,
            'grade_timeout': args.grade_timeout,
            'allow_platform_drift': args.allow_platform_drift,
        }
        if provenance is not None:
            grade_kwargs['provenance'] = provenance
        with grade_environment(args):
            report = docker_grade.grade(root, **grade_kwargs)
        if provenance is not None and isinstance(report, dict):
            report = {**report, **provenance}
    else:
        with grade_environment(args):
            if args.command == 'grade' and getattr(args, 'image', None):
                from . import docker_grade
                report = docker_grade.grade(
                    root, image=args.image, grade_timeout=args.grade_timeout,
                    allow_platform_drift=getattr(args, 'allow_platform_drift', False),
                )
            else:
                report = grading.grade(root, execute=args.command == 'grade',
                                       allow_platform_drift=getattr(args, 'allow_platform_drift', False))
    return {'run_id': run_id, 'result': str(root / (report['evaluation_id'] + '.json')),
            **{key: value for key, value in report.items() if key != 'gates'}}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = dispatch(args)
    except (ValueError, OSError, RuntimeError, KeyError, ImportError) as exc:
        print(f'cfubench: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return int(result.get('status') in ('failed', 'invalid', 'infra_error',
                                         'agent_error', 'timeout'))


if __name__ == '__main__':
    raise SystemExit(main())
