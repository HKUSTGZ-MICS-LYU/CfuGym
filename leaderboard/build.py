"""Build a standalone Pages directory from reviewed single-submit summaries."""

import json
import math
from pathlib import Path
import random
import shutil
from statistics import geometric_mean, median

from cfubench.embench import PRESETS, LANGUAGES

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
    inp, cached, out = (count(usage[k]) for k in ('input_tokens', 'cached_input_tokens', 'output_tokens'))
    if cached > inp:
        raise ValueError('cached input exceeds total input')
    rates = [prices[k] for k in ('input', 'cached', 'output')]
    if not all(type(p) in (float, int) and math.isfinite(p) and p >= 0 for p in rates):
        raise ValueError('invalid USD rate')
    return sum(n * p for n, p in zip((inp - cached, cached, out), rates)) / 1_000_000


def task_result(record, prices):
    status = record['status']
    if status not in ('passed', 'failed', 'invalid', 'timeout', 'no_submission'):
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
    return dict(status=status, score=score, speed=speed, cells=cells,
                cost=cost(record.get('usage'), prices))


def summarize(entry, preset):
    meta = {k: entry[k] for k in ('model', 'agent', 'language')}
    if meta['language'] not in LANGUAGES or not all(isinstance(s, str) and s.strip() for s in meta.values()):
        raise ValueError('invalid model, agent or HDL')
    tasks, weights = preset['tasks'], preset['weights']
    if set(entry['results']) != set(tasks):
        raise ValueError('expected exactly one result per preset task')
    results = {t: task_result(entry['results'][t], entry.get('prices')) for t in tasks}
    passed = [r for r in results.values() if r['status'] == 'passed']
    weights = weights or dict.fromkeys(tasks, 1)
    score = sum(results[t]['score'] * weights[t] for t in tasks) / sum(weights.values())
    costs = [r['cost'] for r in results.values()]
    total = None if None in costs else sum(costs)
    return dict(**meta, results=results, score=score, passed=len(passed),
                speed=geometric_mean(r['speed'] for r in passed) if passed else None,
                cells=median(r['cells'] for r in passed) if passed else None,
                cost=total, average=total / len(tasks) if total is not None else None)


def samples():
    """Fictional observations and rates for UI preview, never mixed with real entries."""
    rng = random.Random(541)
    models = [
        ('Claude Opus 4.6', 'Claude Code', 'verilog', 17, 4.7, 5),
        ('GPT-5.3 Codex', 'Codex', 'verilog', 16, 4.3, 3),
        ('Gemini 3 Pro', 'Gemini CLI', 'spinal', 15, 3.6, 2),
        ('Claude Sonnet 4.5', 'OpenCode', 'amaranth', 14, 3.3, 3),
        ('DeepSeek V3.2', 'OpenCode', 'verilog', 13, 3.0, .35),
        ('Qwen3-Coder', 'OpenCode', 'spinal', 12, 2.6, .6),
        ('GPT-5 Mini', 'Codex', 'verilog', 11, 2.4, .45),
        ('Devstral 2', 'OpenCode', 'amaranth', 10, 2, .8),
    ]
    entries = []
    for model, agent, language, n, gain, price in models:
        results = {}
        for i, task in enumerate(rng.sample(PRESETS['full']['tasks'], 19)):
            usage = dict(input_tokens=rng.randint(160000, 480000), cached_input_tokens=rng.randint(0, 155000),
                         output_tokens=rng.randint(9000, 43000))
            results[task] = dict(status='passed' if i < n else rng.choice(['failed', 'invalid', 'timeout']),
                                 reference_cycles=1_000_000, cfu_cycles=int(1_000_000 / rng.uniform(.55 * gain, 1.5 * gain)),
                                 num_cells=rng.randint(1600, 24500), usage=usage)
        entries.append(dict(model=model, agent=agent, language=language, results=results,
                            prices=dict(input=price, cached=price / 5, output=price * 4)))
    mini = [dict(e, results={t: e['results'][t] for t in PRESETS['mini']['tasks']}) for e in entries]
    return dict(full=entries, mini=mini)


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON key')
    return obj


def build():
    source = ROOT / 'results.json'
    demo = not source.exists()
    data = samples() if demo else json.loads(source.read_text(), object_pairs_hook=unique_keys)
    if not data or data.keys() - PRESETS.keys():
        raise ValueError('expected full and/or mini suites')
    output = dict(demo=demo, suites={})
    for name, preset in PRESETS.items():
        entries = [summarize(e, preset) for e in data.get(name, [])]
        if len({(e['model'], e['agent'], e['language']) for e in entries}) != len(entries):
            raise ValueError(f'duplicate configuration in {name}')
        entries.sort(key=lambda e: -e['score'])
        output['suites'][name] = dict(**preset, entries=entries)
    payload = json.dumps(output, allow_nan=False, separators=(',', ':'))
    site = ROOT / '_site'
    shutil.copytree(ROOT / 'web', site, dirs_exist_ok=True)
    (site / 'data.js').write_text('const board = ' + payload + ';\n')
    print(f'Built {site} ({"sample" if demo else "reviewed"} data)')


if __name__ == '__main__':
    build()
