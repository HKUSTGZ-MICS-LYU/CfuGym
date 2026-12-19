"""Build a standalone Pages directory from reviewed single-submit summaries."""

import json
import math
from pathlib import Path
import shutil
from statistics import geometric_mean, median

from cfubench.__main__ import parser
from cfubench.broker import MAX_CHECKS
from cfubench.embench import PRESETS, LANGUAGES
from cfubench.opencode import PLAN_TIMEOUT_SECONDS

ROOT = Path(__file__).parent
LIMIT = 100_000
FLOOR = 105


def count(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'expected integer >= {minimum}')
    return value


def cost(usage, prices):
    if usage is None or prices is None:
        return None
    inp, cached, out = usage_counts(usage)
    rates = [prices[k] for k in ('input', 'cached', 'output')]
    if not all(type(p) in (float, int) and math.isfinite(p) and p >= 0 for p in rates):
        raise ValueError('invalid USD rate')
    return sum(n * p for n, p in zip((inp - cached, cached, out), rates)) / 1_000_000


def usage_counts(usage):
    if usage is None:
        return None
    inp, cached, out = (count(usage[k]) for k in ('input_tokens', 'cached_input_tokens', 'output_tokens'))
    if cached > inp:
        raise ValueError('cached input exceeds total input')
    return inp, cached, out


def total(values):
    return None if None in values else sum(values)


def task_result(record, prices):
    status = record['status']
    if status not in ('passed', 'failed', 'invalid', 'timeout',
                      'budget_exhausted', 'no_submission'):
        raise ValueError(f'undecided or unknown status: {status}')
    speed = cells = None
    score = 0
    if status == 'passed':
        ref, cfu = (count(record[k], 1) for k in ('reference_cycles', 'cfu_cycles'))
        cells = count(record['num_cells'])
        if ref * 100 // cfu < FLOOR or cells > LIMIT:
            raise ValueError('passed result contradicts v1 gates')
        speed = ref / cfu
        score = 100 * (1 - cfu / ref) / (1 + cells / LIMIT)
    usage = record.get('usage')
    tokens = usage_counts(usage)
    return dict(status=status, score=score, speed=speed, cells=cells,
                input_tokens=tokens[0] if tokens else None,
                output_tokens=tokens[2] if tokens else None,
                cost=cost(usage, prices))


def summarize(entry, preset):
    meta = {k: entry[k] for k in ('model', 'agent', 'language')}
    if meta['language'] not in LANGUAGES or not all(isinstance(s, str) and s.strip() for s in meta.values()):
        raise ValueError('invalid model, agent or HDL')
    provider = entry.get('provider')
    if provider is not None and (not isinstance(provider, str) or not provider.strip()):
        raise ValueError('provider must be a non-empty string or null')
    meta['provider'] = provider.strip() if provider else None
    effort = entry.get('reasoning_effort')
    if effort is not None and (not isinstance(effort, str) or not effort.strip()):
        raise ValueError('reasoning_effort must be a non-empty label or null')
    plan = entry.get('plan_first')
    if plan is not None and not isinstance(plan, bool):
        raise ValueError('plan_first must be a boolean or null')
    meta.update(reasoning_effort=effort.strip().lower() if effort else None, plan_first=plan)
    tasks, weights = preset['tasks'], preset['weights']
    if set(entry['results']) != set(tasks):
        raise ValueError('expected exactly one result per preset task')
    results = {t: task_result(entry['results'][t], entry.get('prices')) for t in tasks}
    passed = [r for r in results.values() if r['status'] == 'passed']
    weights = weights or dict.fromkeys(tasks, 1)
    score = sum(results[t]['score'] * weights[t] for t in tasks) / sum(weights.values())
    costs = [r['cost'] for r in results.values()]
    cost_total = total(costs)
    return dict(**meta, results=results, score=score, passed=len(passed),
                speed=geometric_mean(r['speed'] for r in passed) if passed else None,
                cells=median(r['cells'] for r in passed) if passed else None,
                input_tokens=total([r['input_tokens'] for r in results.values()]),
                output_tokens=total([r['output_tokens'] for r in results.values()]),
                cost=cost_total, average=cost_total / len(tasks) if cost_total is not None else None)


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON key')
    return obj


def benchmark_defaults():
    """Expose only public benchmark defaults, never a run's arguments or credentials."""
    args = parser().parse_args(['benchmark'])
    preset = args.preset or 'mini'
    tasks = PRESETS[preset]['tasks']
    fields = ('agent', 'hw_lang', 'plan_first', 'image', 'allow_network', 'repeats', 'jobs',
              'timeout', 'grade_timeout', 'max_llm_calls', 'max_total_tokens')
    return dict(preset=preset, task_count=len(tasks), max_checks=MAX_CHECKS,
                plan_timeout=PLAN_TIMEOUT_SECONDS, **{key: getattr(args, key) for key in fields})


def build():
    source = ROOT / 'results.json'
    data = json.loads(source.read_text(), object_pairs_hook=unique_keys) if source.exists() else {}
    if not isinstance(data, dict) or data.keys() - PRESETS.keys():
        raise ValueError('expected full and/or mini suites')
    output = dict(suites={}, defaults=benchmark_defaults())
    for name, preset in PRESETS.items():
        entries = [summarize(e, preset) for e in data.get(name, [])]
        configs = {(e['model'], e['provider'], e['agent'], e['language'],
                    e['reasoning_effort'], e['plan_first']) for e in entries}
        if len(configs) != len(entries):
            raise ValueError(f'duplicate configuration in {name}')
        entries.sort(key=lambda e: -e['score'])
        output['suites'][name] = dict(**preset, entries=entries)
    payload = json.dumps(output, allow_nan=False, separators=(',', ':'))
    site = ROOT / '_site'
    shutil.copytree(ROOT / 'web', site, dirs_exist_ok=True)
    (site / 'data.js').write_text('const board = ' + payload + ';\n')
    print(f'Built {site}')


if __name__ == '__main__':
    build()
