"""Bridge to the existing CFU validators. No graph, LLM, repair or optimization run."""

import json
from uuid import uuid4

from agents.cfu_design_agent.benchmark import embench, embench_integrity
from agents.cfu_design_agent.flow import outcome
from agents.cfu_design_agent.runtime import commands, effects, isolated_sim, resource_slots, stage_services, tools
from agents.cfu_design_agent.stages import profile
from agents.cfu_design_agent.stages.implement import intrinsics
from agents.cfu_design_agent.stages.verify import cost, soc, software

from . import platform_snapshot, runs
from .embench import ROOT


class InvalidSubmission(ValueError):
    pass


def prepare_state(task, evaluation):
    """Use a fresh private run, not the agent's tree, on every replay."""
    run_root = f'agents/generated/runs/{evaluation}'
    (ROOT / run_root).mkdir(mode=0o700, parents=True)
    state = dict(workdir=str(ROOT), run_id=evaluation, run_root=run_root,
                 benchmark_name=task.name, agent_cfu=True, hw_lang=task.hw_lang,
                 cost_backend=task.cost_backend, target_frequency_mhz=task.target_frequency_mhz,
                 fpga_part=task.fpga_part, eda_timeout=task.eda_timeout, vivado_threads=task.vivado_threads,
                 max_yosys_cells=task.max_yosys_cells,
                 workload_spec={'source_kind': 'embench', 'benchmark_name': task.name},
                 isa_contract=False, isa_spec={}, conformance_mode='off',
                 run_commands=False, apply_patch=True, dry_run=False, max_iters=1,
                 implementation_design_type='complete', evaluation_id=evaluation)
    box = stage_services._toolbox_for_stage(state, 'prepare_benchmark')
    box.seed_design_workspace()
    project = embench.prepare_embench_benchmark(box, state['workload_spec'])
    if project['verification'] != 'bench_verify':
        raise ValueError('workload lacks a real verifier')
    stage_services._artifacts(state).write_yaml('prepare_benchmark', '04_benchmark/embench.yaml',
                                                 project, status='produced')
    state['benchmark_project'] = project
    box = stage_services._toolbox_for_stage(state, 'implementation')
    intrinsics._write_intrinsics_header(state, box)
    state['design_baseline'] = intrinsics._initial_design_baseline(state, box)
    return state


def admit(state, sources):
    run, name = state['run_root'], state['benchmark_name']
    box = stage_services._toolbox_for_stage(state, 'implementation')
    config = embench.config_workspace(run, name, 'cfu')
    design = tools.design_workspace_paths(run, state['hw_lang']).values()
    targets = {f'design/{path.split("/")[-1]}': path for path in design}
    targets.update({path.removeprefix(config + '/'): path
                    for path, _ in stage_services._software_targets(state, box)})
    if sources.keys() != targets.keys():
        raise InvalidSubmission('submitted paths differ from private workspace targets')
    pending = {targets[key]: value for key, value in sources.items()}
    problems = embench_integrity.validate_candidate(ROOT, run, name, pending)
    if problems:
        raise InvalidSubmission('; '.join(problems))
    for path, text in pending.items():
        box.write_text(path, text)
    problems = stage_services.benchmark_integrity_problems(box)
    problems.extend(stage_services.hardware_integrity_problems(state, box))
    sw = stage_services._software_targets(state, box)
    used, reason = intrinsics._software_usage_check(state, box, sw)
    if not used:
        problems.append(reason)
    if not all(intrinsics._candidate_change_domains(state, box).values()):
        problems.append('both hardware and software must change')
    if problems:
        raise InvalidSubmission('; '.join(problems))
    # These gates attest admission and source identity only, never correctness.
    state['gates'] = {
        'implementation_hw': {'ok': True, 'candidate_hash': intrinsics._hardware_candidate_hash(state, box)},
        'implementation_sw': {'ok': True, 'candidate_hash': intrinsics._software_candidate_hash(box, sw)},
    }
    return pending


def reference(state):
    if not (ROOT / 'sw/MiCo-Lib/targets/vexii_soc.mk').is_file():
        raise RuntimeError('missing MiCo-Lib; run git -C sw submodule update --init -- MiCo-Lib')
    box = stage_services._toolbox_for_stage(state, 'profile')
    run, name = state['run_root'], state['benchmark_name']
    build = embench.build_command(run, name, 'reference')
    elf = embench.elf_path(run, name, 'reference')
    sim, = commands.agent_cfu_sim_commands(state, state['isa_spec'], elf=elf, baseline=True)
    for kind, argv in [('embench_build', build), ('soc_sim', sim)]:
        result = effects.run_command(state, box, argv, stage='profile', rung=kind, command_id=kind,
                                     timeout=3600, mutate=kind == 'embench_build', log_stage='profile')
        if result.get('returncode') != 0 or result.get('timed_out'):
            raise RuntimeError(f'reference {kind} failed; see {run}/05_profile/')
    parsed = result.get('parsed') or {}
    records = parsed.get('embench_profile') or embench.parse_profile(result.get('stdout_tail', ''))
    problems = profile._baseline_problems(records, name)
    if (problems or (parsed.get('verify') or {}).get('status') == 'fail' or
            not (records.get(name, {}).get('verify') == 1 or (parsed.get('verify') or {}).get('status') == 'pass')):
        raise RuntimeError(f'invalid scalar baseline: {problems}')
    state['embench_profiles'] = {'reference': records}


def evaluate(state):
    state['run_commands'] = True
    reference(state)
    below_floor = False
    for key, step in [('hw_build', soc.generate_soc), ('sw_build', software.build_sw),
                      ('sim', software.simulate), ('cost', cost.estimate_cost)]:
        update = step(state)
        state = outcome.merge_updates(state, update)
        for result in update.get('validation_results', []) + update.get('cost_results', []):
            if result.get('timeout_phase') in ('workspace_wait', 'slot_wait', 'vivado_slot_wait'):
                return {'status': 'infra_error', 'stage': key, 'reason': result['timeout_phase'],
                        'gates': state['gates']}
        gate = update.get('gates', {}).get(key, {})
        if (key == 'sim' and gate.get('terminal_reason') == 'speedup_floor' and
                gate.get('performance_valid') and not gate.get('skipped') and not gate.get('cancelled')):
            # Keep diagnostic cost even for a correct but slow design. Never turn it into a pass.
            below_floor = True
            continue
        if gate.get('ok') is not True or gate.get('skipped') or gate.get('cancelled'):
            return {'status': 'failed', 'stage': key, 'reason': gate.get('terminal_reason') or
                    gate.get('reason') or '; '.join(update.get('errors', [])) or 'missing verdict',
                    'gates': state['gates']}
    if below_floor:
        return {'status': 'failed', 'stage': 'sim', 'reason': 'speedup_floor', 'gates': state['gates']}
    return {'status': 'passed', 'gates': state['gates']}


def _check_state(task, evaluation, sources):
    state = prepare_state(task, evaluation)
    pending = admit(state, sources)
    for name, text in pending.items():
        path = ROOT / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != text.encode():
            raise InvalidSubmission('candidate changed during evaluation')
    return state, pending


def check_sources(task, evaluation, sources):
    """Static admission check used by the in-sandbox preflight endpoint."""
    report = {'evaluation_id': evaluation, 'task': task.name,
              'cost_backend': task.cost_backend, 'hw_lang': task.hw_lang,
              'trust': 'local-development'}
    try:
        _check_state(task, evaluation, sources)
        report['status'] = 'admitted'
    except InvalidSubmission as exc:
        report.update(status='invalid', reason=str(exc))
    except (RuntimeError, ValueError, OSError) as exc:
        report.update(status='infra_error', reason=str(exc))
    return report


def grade(root, *, execute=False, allow_platform_drift=False, provenance=None):
    task, receipt, sources = runs.replay(root)
    evaluation = 'bench_' + uuid4().hex
    task_record = json.loads((root / 'task.json').read_text())
    recorded_platform = (task_record.get('platform') or {}).get('manifest_digest')
    if execute and recorded_platform and not allow_platform_drift:
        current_platform = platform_snapshot.ensure_snapshot().digest
        if current_platform != recorded_platform:
            raise ValueError(
                'platform snapshot changed since task preparation '
                f'({recorded_platform} -> {current_platform}); use --allow-platform-drift for local debugging'
            )
    report = {'evaluation_id': evaluation, 'candidate_digest': receipt['candidate_digest'],
              'task_digest': receipt['task_digest'], 'cost_backend': task.cost_backend,
              'hw_lang': task.hw_lang, 'task': task.name, 'trust': 'local-development'}
    report.update(runs.network_metadata(root))
    if task_record.get('platform'):
        report['platform'] = task_record['platform']
    if isinstance(provenance, dict):
        report.update(provenance)
    try:
        if execute:
            report['sim_protocol'] = isolated_sim.protocol()
            if task.cost_backend == 'vivado':
                report['vivado_slots'] = resource_slots.vivado_slots()
        state, pending = _check_state(task, evaluation, sources)
        report.update(evaluate(state) if execute else {'status': 'admitted'})
        for name, text in pending.items():
            path = ROOT / name
            if path.is_symlink() or not path.is_file() or path.read_bytes() != text.encode():
                raise InvalidSubmission('candidate changed during evaluation')
    except InvalidSubmission as exc:
        report.pop('gates', None)
        report.update(status='invalid', reason=str(exc))
    except (RuntimeError, ValueError, OSError) as exc:
        report.update(status='infra_error', reason=str(exc))
    runs.publish(root / (evaluation + '.json'), report)
    return report
