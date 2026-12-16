"""python -m cfubench: local Embench co-design pilot."""

import argparse
import json
from pathlib import Path
import sys
from uuid import uuid4

from . import embench, opencode, runs


def parser():
    cli = argparse.ArgumentParser(prog='cfubench', description=__doc__)
    sub = cli.add_subparsers(dest='command', required=True)
    sub.add_parser('list', help='check and list the 19 Embench tasks')
    for action in ('prepare', 'run'):
        cmd = sub.add_parser(action, help='prepare an editable task' if action == 'prepare'
                             else 'run OpenCode and seal the submission; no host grading')
        cmd.add_argument('--task', required=True, choices=embench.TASKS)
        cmd.add_argument('--hw-lang', choices=embench.LANGUAGES, default='spinal')
        cmd.add_argument('--cost-backend', choices=embench.BACKENDS, default='yosys')
        cmd.add_argument('--fpga-part', default=embench.Task.fpga_part)
        cmd.add_argument('--target-frequency-mhz', type=float, default=embench.Task.target_frequency_mhz)
        cmd.add_argument('--max-yosys-cells', type=int, default=embench.Task.max_yosys_cells)
        cmd.add_argument('--eda-timeout', type=int, default=embench.Task.eda_timeout)
        cmd.add_argument('--vivado-threads', type=int, default=embench.Task.vivado_threads)
        cmd.add_argument('--run-id', default=None)
        cmd.add_argument('--prompt-file', type=Path, help='extra UTF-8 solver instructions')
        if action == 'run':
            cmd.add_argument('--agent', choices=['opencode'], default='opencode')
            cmd.add_argument('--opencode-bin', default='opencode')
            cmd.add_argument('--model', required=True, help='provider/model')
            cmd.add_argument('--config', type=Path, help='dedicated solver-visible OpenCode JSON config')
            cmd.add_argument('--allow-network', action='store_true', help='share host network (open track only)')
            cmd.add_argument('--timeout', type=int, default=1800, help='solve budget in seconds')
    for action, help_text in [('submit', 'seal a manually edited workspace'),
                              ('check', 'validate a sealed submission without running candidate code'),
                              ('grade', 'compile, simulate and estimate cost in a trusted environment')]:
        cmd = sub.add_parser(action, help=help_text)
        cmd.add_argument('run_id')
        if action == 'grade':
            cmd.add_argument('--trusted-local', required=True, action='store_true',
                             help='execute reviewed candidate code on this worker, outside the solver sandbox')
    return cli


def dispatch(args):
    if args.command == 'list':
        embench.check_suite()
        return {'tasks': embench.TASKS, 'languages': embench.LANGUAGES, 'backends': embench.BACKENDS}
    run_id = args.run_id or uuid4().hex
    root = runs.run_dir(run_id)
    if args.command in ('prepare', 'run'):
        task = embench.Task(args.task, args.hw_lang, args.cost_backend, fpga_part=args.fpga_part,
                            target_frequency_mhz=args.target_frequency_mhz, max_yosys_cells=args.max_yosys_cells,
                            eda_timeout=args.eda_timeout, vivado_threads=args.vivado_threads)
        extra = args.prompt_file.read_text(encoding='utf-8') if args.prompt_file else ''
        recipe = None
        if args.command == 'run':
            if args.timeout < 1 or '/' not in args.model or args.model.startswith('-'):
                raise ValueError('expected positive timeout and provider/model')
            recipe = {'name': args.agent, 'model': args.model, 'timeout': args.timeout,
                      'network': args.allow_network, 'custom_config': bool(args.config)}
        root, instruction = runs.prepare(task, run_id, extra=extra, recipe=recipe)
        if args.command == 'prepare':
            return {'run_id': run_id, 'instruction': instruction, 'workspace': str(root / 'work')}
        print(f'OpenCode run: {run_id}', file=sys.stderr, flush=True)
        opencode.solve(root, instruction, binary=args.opencode_bin, model=args.model,
                       timeout=args.timeout, config=args.config, network=args.allow_network)
    if args.command in ('run', 'submit'):
        receipt = runs.seal(root)
        return {'run_id': run_id, 'status': 'sealed', 'candidate_digest': receipt['candidate_digest']}
    from . import grading
    report = grading.grade(root, execute=args.command == 'grade')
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
    return int(result.get('status') in ('failed', 'invalid', 'infra_error'))


if __name__ == '__main__':
    raise SystemExit(main())
