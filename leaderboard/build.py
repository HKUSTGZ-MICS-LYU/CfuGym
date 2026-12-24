"""Build a standalone Pages directory from reviewed single-submit summaries."""

import json
import math
from pathlib import Path
import re
import shutil
from statistics import geometric_mean, median

from cfubench.__main__ import parser
from cfubench.broker import MAX_CHECKS
from cfubench.embench import PRESETS, LANGUAGES
from cfubench.opencode import PLAN_TIMEOUT_SECONDS

ROOT = Path(__file__).parent
LIMIT = 100_000
FLOOR = 105
BASELINE_SCHEMA = 'cfubench-vivado-baselines/1'

RULE_ORDER = ('naive_yosys', 'vivado')
DEFAULT_RULE = 'naive_yosys'
VIVADO_DEFAULT_PART = 'xcau25p-ffvb676-2-e'
VIVADO_AREA_WEIGHTS = {'lut': 0.4, 'ff': 0.2, 'bram_36k': 0.2, 'dsp': 0.2}
VIVADO_PART_CAPACITIES = {
    'xcau25p-ffvb676-2-e': {'lut': 141_000, 'ff': 282_000, 'bram_36k': 300, 'dsp': 1_200},
}
VIVADO_FMAX_GAIN_CAP = 1.10
VIVADO_AREA_HALF_POINTS = 10.0
VIVADO_RESOURCE_FIELDS = tuple(VIVADO_AREA_WEIGHTS)
STATUSES = ('passed', 'failed', 'invalid', 'timeout',
            'budget_exhausted', 'no_submission')
REASON_RE = re.compile(r'[a-z][a-z0-9_.-]{0,63}')


def count(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'expected integer >= {minimum}')
    return value


def finite_number(value, name, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    if not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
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


def _usage_result(record, prices):
    usage = record.get('usage')
    tokens = usage_counts(usage)
    return dict(input_tokens=tokens[0] if tokens else None,
                cached_input_tokens=tokens[1] if tokens else None,
                cache_ratio=(tokens[1] / tokens[0] if tokens and tokens[0] else None),
                output_tokens=tokens[2] if tokens else None,
                cost=cost(usage, prices))


def _speedup(record):
    ref, cfu = (count(record[k], 1) for k in ('reference_cycles', 'cfu_cycles'))
    if ref * 100 // cfu < FLOOR:
        raise ValueError('passed result contradicts v1 gates')
    return ref / cfu


def _matching_baseline(baselines, part, target):
    matches = [record for record in (baselines or {}).values()
               if record.get('part') == part
               and record.get('target_frequency_mhz') == target]
    return matches[0] if len(matches) == 1 else None


def _vivado_passed_result(record, prices, baselines=None):
    """Derive reviewed Vivado evidence; never infer missing timing or area."""
    raw_speed = _speedup(record)
    if 'num_cells' in record:
        if count(record['num_cells']) > LIMIT:
            raise ValueError('passed result contradicts v1 gates')
    part = record.get('part')
    if not isinstance(part, str) or part not in VIVADO_PART_CAPACITIES:
        raise ValueError('unknown or missing Vivado part capacity')
    target = finite_number(record.get('target_frequency_mhz'), 'target_frequency_mhz')
    if target <= 0 or target > 1000:
        raise ValueError('target_frequency_mhz must be in (0, 1000]')
    setup = finite_number(record.get('setup_slack_ns'), 'setup_slack_ns', minimum=0)
    hold = finite_number(record.get('hold_slack_ns'), 'hold_slack_ns', minimum=0)
    period_ns = 1000.0 / target
    available_ns = period_ns - setup
    if available_ns <= 0:
        raise ValueError('setup slack is incompatible with the target clock')
    fmax = 1000.0 / available_ns
    reference_fmax = record.get('reference_fmax_mhz')
    if reference_fmax is None:
        baseline_key = record.get('baseline_key')
        if baseline_key is not None:
            if not isinstance(baseline_key, str) or baseline_key not in (baselines or {}):
                raise ValueError('unknown baseline_key')
            baseline = baselines[baseline_key]
            if baseline.get('part') != part or baseline.get('target_frequency_mhz') != target:
                raise ValueError('baseline_key does not match part and target frequency')
            reference_fmax = baseline['fmax_mhz']
        else:
            baseline = _matching_baseline(baselines, part, target)
            reference_fmax = baseline['fmax_mhz'] if baseline is not None else target
    reference_fmax = finite_number(reference_fmax, 'reference_fmax_mhz')
    if reference_fmax <= 0:
        raise ValueError('reference_fmax_mhz must be positive')
    freq_factor = min(fmax / reference_fmax, VIVADO_FMAX_GAIN_CAP)
    area = record.get('cfu_area')
    if not isinstance(area, dict):
        raise ValueError('cfu_area must be an object with LUT/FF/BRAM36/DSP counts')
    used = {}
    capacity = VIVADO_PART_CAPACITIES[part]
    for name in VIVADO_RESOURCE_FIELDS:
        if name not in area:
            raise ValueError(f'cfu_area is missing {name}')
        used[name] = finite_number(area[name], f'cfu_area.{name}', minimum=0)
    area_score = 100.0 * sum(
        VIVADO_AREA_WEIGHTS[name] * used[name] / capacity[name]
        for name in VIVADO_RESOURCE_FIELDS
    )
    effective_speed = raw_speed * freq_factor
    score = 100.0 * max(0.0, 1.0 - 1.0 / effective_speed) / (
        1.0 + area_score / VIVADO_AREA_HALF_POINTS
    )
    return {
        'status': 'passed', 'score': score,
        'speed': effective_speed, 'raw_speed': raw_speed, 'fmax_mhz': fmax,
        'reference_fmax_mhz': reference_fmax, 'freq_factor': freq_factor,
        'area_score': area_score, 'setup_slack_ns': setup,
        'hold_slack_ns': hold, 'part': part, 'target_frequency_mhz': target,
        'reason': None,
        **used, **_usage_result(record, prices),
    }


def _vivado_empty_result(status):
    return {
        'status': status, 'score': 0, 'speed': None, 'raw_speed': None,
        'fmax_mhz': None, 'reference_fmax_mhz': None, 'freq_factor': None,
        'area_score': None, 'setup_slack_ns': None, 'hold_slack_ns': None,
        'part': None, 'target_frequency_mhz': None,
        **{name: None for name in VIVADO_RESOURCE_FIELDS},
    }


def _result_reason(record, status):
    reason = record.get('reason')
    if status == 'passed':
        if reason is not None:
            raise ValueError('passed result must not include a reason')
        return None
    if reason is None:
        if status == 'failed':
            raise ValueError('failed result must include a reason')
        return None
    if not isinstance(reason, str) or not REASON_RE.fullmatch(reason):
        raise ValueError('reason must be a short lowercase code')
    return reason


def _result_annotations(record):
    annotations = {}
    for field in ('budget_exhausted', 'forced_grade'):
        if field not in record:
            continue
        value = record[field]
        if not isinstance(value, bool):
            raise ValueError(f'{field} must be a boolean')
        if value:
            annotations[field] = True
    trigger = record.get('grade_trigger')
    if trigger is not None:
        if trigger not in ('budget_exhausted', 'timeout'):
            raise ValueError('grade_trigger must be budget_exhausted or timeout')
        annotations['grade_trigger'] = trigger
    if annotations.get('budget_exhausted') and 'grade_trigger' not in annotations:
        annotations['grade_trigger'] = 'budget_exhausted'
    return annotations


def task_result(record, prices, rule=DEFAULT_RULE, baselines=None):
    if rule not in RULE_ORDER:
        raise ValueError(f'unknown scoring rule: {rule}')
    if not isinstance(record, dict):
        raise ValueError('result must be an object')
    status = record.get('status')
    if status not in STATUSES:
        raise ValueError(f'undecided or unknown status: {status}')
    reason = _result_reason(record, status)
    annotations = _result_annotations(record)
    if rule == 'naive_yosys':
        speed = cells = None
        score = 0
        if status == 'passed':
            speed = _speedup(record)
            cells = count(record['num_cells'])
            if cells > LIMIT:
                raise ValueError('passed result contradicts v1 gates')
            score = 100 * (1 - 1 / speed) / (1 + cells / LIMIT)
        return dict(status=status, score=score, speed=speed, cells=cells,
                    reason=reason, **annotations,
                    **_usage_result(record, prices))
    if status == 'passed':
        return dict(_vivado_passed_result(record, prices, baselines), **annotations)
    return dict(**_vivado_empty_result(status), reason=reason, **annotations,
                **_usage_result(record, prices))


def summarize(entry, preset, rule=DEFAULT_RULE, baselines=None):
    if rule not in RULE_ORDER:
        raise ValueError(f'unknown scoring rule: {rule}')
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
    if not isinstance(entry.get('results'), dict) or set(entry['results']) != set(tasks):
        raise ValueError('expected exactly one result per preset task')
    results = {
        t: task_result(entry['results'][t], entry.get('prices'), rule, baselines)
        for t in tasks
    }
    passed = [r for r in results.values() if r['status'] == 'passed']
    weights = weights or dict.fromkeys(tasks, 1)
    score = sum(results[t]['score'] * weights[t] for t in tasks) / sum(weights.values())
    costs = [r['cost'] for r in results.values()]
    cost_total = total(costs)
    input_total = total([r['input_tokens'] for r in results.values()])
    cached_total = total([r['cached_input_tokens'] for r in results.values()])
    row = dict(**meta, results=results, score=score, passed=len(passed),
               input_tokens=input_total,
               cached_input_tokens=cached_total,
               cache_ratio=(cached_total / input_total
                            if cached_total is not None and input_total else None),
               output_tokens=total([r['output_tokens'] for r in results.values()]),
               cost=cost_total,
               average=cost_total / len(tasks) if cost_total is not None else None)
    if rule == 'naive_yosys':
        row.update(speed=geometric_mean(r['speed'] for r in passed) if passed else None,
                   cells=median(r['cells'] for r in passed) if passed else None)
    else:
        row.update(
            speed=geometric_mean(r['speed'] for r in passed) if passed else None,
            raw_speed=geometric_mean(r['raw_speed'] for r in passed) if passed else None,
            fmax_mhz=median(r['fmax_mhz'] for r in passed) if passed else None,
            area_score=median(r['area_score'] for r in passed) if passed else None,
            **{name: median(r[name] for r in passed) if passed else None
               for name in VIVADO_RESOURCE_FIELDS},
        )
    return row


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON key')
    return obj


def load_baselines():
    path = ROOT / 'vivado-baseline.json'
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique_keys)
    if not isinstance(data, dict) or data.get('schema') != BASELINE_SCHEMA:
        raise ValueError('unsupported Vivado baseline record schema')
    records = data.get('baselines')
    if not isinstance(records, dict):
        raise ValueError('Vivado baseline collection is missing baselines')
    result = {}
    for key, record in records.items():
        if not isinstance(record, dict) or record.get('key') != key or record.get('status') != 'passed':
            raise ValueError('invalid Vivado baseline record')
        fmax = finite_number(record.get('fmax_mhz'), 'baseline.fmax_mhz')
        target = finite_number(record.get('target_frequency_mhz'), 'baseline.target_frequency_mhz')
        if fmax <= 0 or target <= 0 or not isinstance(record.get('part'), str):
            raise ValueError('invalid Vivado baseline record values')
        result[key] = record
    return result


def benchmark_defaults():
    """Expose only public benchmark defaults, never a run's arguments or credentials."""
    args = parser().parse_args(['benchmark'])
    preset = args.preset or 'mini'
    tasks = PRESETS[preset]['tasks']
    fields = ('agent', 'hw_lang', 'plan_first', 'image', 'allow_network', 'repeats', 'jobs',
              'timeout', 'grade_timeout', 'max_llm_calls', 'max_total_tokens')
    return dict(preset=preset, task_count=len(tasks), max_checks=MAX_CHECKS,
                plan_timeout=PLAN_TIMEOUT_SECONDS, **{key: getattr(args, key) for key in fields})


def rule_metadata():
    return {
        'naive_yosys': {
            'id': 'naive_yosys', 'label': 'Naive Yosys Flow', 'kind': 'naive_yosys',
            'description': 'Single-submit Yosys flow on standalone CFU generic cells.',
            'score_formula': '100 × (1 − 1 / speedup) / (1 + cells / 100,000)',
        },
        'vivado': {
            'id': 'vivado', 'label': 'Vivado-based FPGA Flow', 'kind': 'vivado',
            'description': 'Single-submit Vivado flow using post-route setup timing and weighted CFU area.',
            'score_formula': '100 × max(0, 1 − 1 / effective_speedup) / (1 + area_score / 10)',
            'fmax_gain_cap': VIVADO_FMAX_GAIN_CAP,
            'area_half_points': VIVADO_AREA_HALF_POINTS,
            'area_weights': dict(VIVADO_AREA_WEIGHTS),
            'default_part': VIVADO_DEFAULT_PART,
            'part_capacities': {part: dict(values) for part, values in VIVADO_PART_CAPACITIES.items()},
        },
    }


def _load_rule_input(data):
    if not isinstance(data, dict):
        raise ValueError('expected a results object')
    if not data:
        return {rule: {} for rule in RULE_ORDER}
    if set(data) <= set(PRESETS):
        source = {DEFAULT_RULE: data}
    elif set(data) <= set(RULE_ORDER):
        source = data
    else:
        raise ValueError('expected legacy full/mini suites or rule keys')
    result = {rule: {} for rule in RULE_ORDER}
    for rule, suites in source.items():
        if not isinstance(suites, dict):
            raise ValueError(f'expected suites object for {rule}')
        if not set(suites) <= set(PRESETS):
            raise ValueError(f'unknown suite key for {rule}')
        for name, entries in suites.items():
            if not isinstance(entries, list):
                raise ValueError(f'expected a list for {rule}/{name}')
            result[rule][name] = entries
    return result


def build():
    source = ROOT / 'results.json'
    data = json.loads(source.read_text(), object_pairs_hook=unique_keys) if source.exists() else {}
    per_rule = _load_rule_input(data)
    baselines = load_baselines()
    metadata = rule_metadata()
    output = dict(rule_order=list(RULE_ORDER), rules={}, defaults=benchmark_defaults())
    for rule in RULE_ORDER:
        suites_out = {}
        for name, preset in PRESETS.items():
            entries = [summarize(e, preset, rule, baselines)
                       for e in per_rule[rule].get(name, [])]
            configs = {(e['model'], e['provider'], e['agent'], e['language'],
                        e['reasoning_effort'], e['plan_first']) for e in entries}
            if len(configs) != len(entries):
                raise ValueError(f'duplicate configuration in {rule}/{name}')
            entries.sort(key=lambda e: -e['score'])
            suites_out[name] = dict(**preset, entries=entries)
        output['rules'][rule] = {**metadata[rule], 'suites': suites_out}
    payload = json.dumps(output, allow_nan=False, separators=(',', ':'))
    site = ROOT / '_site'
    shutil.copytree(ROOT / 'web', site, dirs_exist_ok=True)
    (site / 'data.js').write_text('const board = ' + payload + ';\n')
    print(f'Built {site}')


if __name__ == '__main__':
    build()
