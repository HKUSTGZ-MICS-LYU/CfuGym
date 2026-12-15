"""Read-only re-score of the two Embench-19 loop sweeps. CSV goes to stdout."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import yaml

from agents.cfu_design_agent.flow.optimize import select_round
from agents.cfu_design_agent.runtime import provenance
from agents.experiments.harness.execution import wall_deadline

ROOT = Path('agents/generated')
EXPERIMENTS = ('emb19-qwen-r3-v3', 'emb19-ds-r3')


def load(path):
    return yaml.load(path.read_bytes(), Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))


def checked(run, path, digest):
    path = Path(path).resolve()
    if not path.is_relative_to(run.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Invalid snapshot: {path}')
    return path


def verify(run, entry):
    """Check archived evidence, never use the mutable final workspace as proof."""
    path = run / '12_review' / 'candidates' / f"{entry['round']:03d}" / 'candidate.yaml'
    ref, = [x for x in load(run / 'run.yaml')['artifacts'] if x['path'] == str(path)]
    snap = load(checked(run, ref['immutable_path'], ref['sha256']))
    for group in ('files', 'aliases', 'delivery_aliases', 'compiled_products'):
        for item in snap[group]:
            checked(run, item['snapshot'], item['sha256'])
    gates = snap['gates']
    delivery = snap['delivery_state']
    sim = gates['sim']
    products = {x['kind']: {'path': x['target'], 'sha256': x['sha256']} for x in snap['compiled_products']}
    proof = provenance.assemble_provenance({**delivery, 'gates': gates}, delivery['input_fingerprints']['sim'], products)
    if (not snap['files'] or not entry['evaluation_id'] or not entry['validated']
            or any(snap['metrics'][k] != entry[k] for k in ('round', 'verify_submission', 'evaluation_id', 'speedup_x100', 'cost'))
            or any(not gates[k]['ok'] or gates[k]['evaluation_id'] != entry['evaluation_id']
                   for k in ('sim', 'cost', 'validation_pair'))
            or sim['speedup_x100'] != entry['speedup_x100']
            or not provenance.current_performance(sim, proof)['performance_valid']):
        raise ValueError(f'Inconsistent validation: {path}')
    return ref['sha256']


def evidence(name):
    run = ROOT / 'runs' / name
    path = run / '12_review/optimization_rounds.yaml'
    if not path.exists():
        return {}
    ledger = load(path)
    rounds = ledger['rounds']
    best = select_round(rounds, 'performance')
    if best is None:
        return {}
    initial = min((x for x in rounds if x['validated'] and x['measured'] and not x.get('snapshot_error')),
                  key=lambda x: x['verify_submission'])
    if initial is not best:
        verify(run, initial)
    first = initial['verify_submission']
    if not 1 <= first <= best['verify_submission'] <= 5 or best['round'] != ledger['best_round']:
        raise ValueError(f'Invalid selection: {name}')
    return dict(first=first, best_submission=best['verify_submission'], best_round=best['round'],
                speedup_x100=best['speedup_x100'], lut=best['cost']['lut'], manifest_sha256=verify(run, best))


def select_attempt(attempts, strict):
    # True infrastructure errors can be retried. A wall deadline ends a strict slot.
    for name, record in attempts:
        infra = record['infra']
        if not infra['infra'] or (strict and wall_deadline(record)):
            return name, record
    return attempts[-1]


def rows(exp, *, layer=None, deadline_only=False):
    root = ROOT / 'experiments' / exp
    config = load(root / 'experiment.yaml')
    schedule = config['schedule']
    if layer is not None:
        schedule = [base for base, job in zip(schedule, config['schedule_jobs'], strict=True)
                    if job['layer'] == layer]
    if len(set(schedule)) != 57 or len(schedule) != 57 or config['timeout'] != 10800:
        raise ValueError(f'Unexpected schedule or time budget: {exp}')
    for base in schedule:
        attempts = []
        for retry in range(config['infra_retries'] + 1):
            name = base + (f'-infra{retry}' if retry else '')
            record = json.loads((root / 'runs' / name / 'record.json').read_text())
            if layer is not None and (record['layer'] != layer or record['run_id'] != name
                                      or any('ablation mismatch:' in w for w in record.get('parse_warnings', []))):
                raise ValueError(f'Inconsistent ablation evidence: {name}')
            attempts.append((name, record))
            if not record['infra']['infra'] or (deadline_only and wall_deadline(record)):
                break
        cache = {}
        for policy in (('deadline',) if deadline_only else ('retry', 'deadline')):
            name, record = select_attempt(attempts, policy == 'deadline')
            infra = record['infra']
            if name not in cache:
                cache[name] = evidence(name)
            result = cache[name]
            if record['status'] == 'complete' and not result:
                raise ValueError(f'Missing acceptance proof: {name}')
            yield dict(experiment=exp, policy=policy, benchmark=record['benchmark'], repeat=record['repeat'],
                       attempt=name, raw=infra['infra_kind'] or record['status'],
                       restore_error=bool(record['gates'].get('review', {}).get('delivery_restore_error')),
                       **{f'accept_at_{k}': int(result.get('first', 99) <= k) for k in (1, 3, 5)}, **result)


if __name__ == '__main__':
    data = [row for exp in EXPERIMENTS for row in rows(exp)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(dict.fromkeys(k for row in data for k in row)), lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
