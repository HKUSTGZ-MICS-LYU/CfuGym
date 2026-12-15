"""Plan the two missing arms against archived Qwen A2; never dispatch A2."""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import shutil

from agents.experiments import audit_emb19_incumbents as audit
from agents.experiments.harness import cli, layers

A2 = 'emb19-qwen-r3-v3'
MODEL = 'qwen-4-35B'
ROOT = audit.ROOT / 'experiments'
COMMON = ['--loop', '--loop-policy', 'explore', '--loop-objective', 'performance', '--loop-patience', '5']
COST = ['--cost-backend', 'vivado', '--fpga-part', 'xcau25p-ffvb676-2-e', '--target-frequency-mhz', '100']
CONTROLS = dict(models=[MODEL], hw_langs=['spinal'], repeats=3, max_iters=5, temperature=0.7,
                jobs=6, profile_cache='on', seed=114514, timeout=10800, infra_retries=2,
                infra_backoff=60.0, rate_limit_backoff=300.0, conda_env='mico_env', python='python3 -B')


def check_controls(meta, *, historical):
    strict = meta.get('stop_on_deadline', False)
    if historical and strict:
        raise SystemExit('历史 A2 超时策略不匹配。')
    # Accept only the original four-worker schedule or the exact fast resume preset.
    controls = CONTROLS if strict else dict(CONTROLS, jobs=4)
    extra = ['--conformance-mode', 'dev'] if historical else ['--stop-at-first-accept'] if strict else []
    if any(meta.get(k) != v for k, v in controls.items()) or meta.get('agent_args') != COMMON + extra + COST:
        raise SystemExit('实验参数与历史设计不符，拒绝混用批次。')
    if not meta['sbt_lock']['enabled'] or meta['sbt_lock']['timeout'] != 14400:
        raise SystemExit('sbt 锁设置不一致。')
    if historical:
        if (meta['exp_id'] != A2 or list(meta['layers']) != ['full'] or meta['layers']['full']['flags']
                or meta['visibility'] != 'extended' or len(set(meta['benchmarks'])) != 19):
            raise SystemExit('A2 不是预期的完整组。')
    elif meta['ablation_scheme'] != layers.ISA_PAIR_SCHEME:
        raise SystemExit('目标目录已有其他实验，请换批次标签。')


def check_cells(rows, benchmarks):
    expected = {('deadline', b, r) for b in benchmarks for r in range(1, 4)}
    actual = [(row['policy'], row['benchmark'], int(row['repeat'])) for row in rows]
    if len(actual) != 57 or set(actual) != expected:
        raise SystemExit('缺少或重复的 benchmark/repeat，拒绝合并。')


def historical_rows(benchmarks):
    archive = Path('docs/emb19_incumbents.csv')
    if archive.exists():
        with archive.open(newline='') as f:
            rows = [dict(arm='a2', **r) for r in csv.DictReader(f)
                    if r['experiment'] == A2 and r['policy'] == 'deadline']
    else:
        rows = [dict(arm='a2', **r) for r in audit.rows(A2, deadline_only=True)]
    check_cells(rows, benchmarks)
    return rows


def summarize(exp, benchmarks, history):
    data = []
    for arm in layers.ISA_PAIR:
        rows = [dict(arm=arm, **r) for r in audit.rows(exp, layer=arm, deadline_only=True)]
        check_cells(rows, benchmarks)
        data.extend(rows)
    data.extend(history)
    out = ROOT / exp / 'results'
    out.mkdir(exist_ok=True)
    with (out / 'incumbents.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in history + data for k in row)))
        writer.writeheader()
        writer.writerows(data)
    with (out / 'accept.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['policy', 'arm', 'n', 'accept_at_1', 'accept_at_3', 'accept_at_5'])
        for arm in (*layers.ISA_PAIR, 'a2'):
            group = [r for r in data if r['arm'] == arm]
            counts = [sum(int(r[f'accept_at_{k}']) for r in group) for k in (1, 3, 5)]
            writer.writerow(['deadline', arm, len(group), *counts])
            print(f'deadline {arm} Accept@1/3/5: {counts} / {len(group)}')
    print(f'验收统计：{out}/accept.csv，逐任务证据：{out}/incumbents.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exp')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'emb19-qwen-isa-r3-[a-z0-9][a-z0-9-]{0,30}', args.exp):
        parser.error('invalid experiment tag')
    source = audit.load(ROOT / A2 / 'experiment.yaml')
    check_controls(source, historical=True)
    benchmarks = source['benchmarks']
    history = historical_rows(benchmarks)
    prior = ROOT / args.exp / 'experiment.yaml'
    if prior.exists():
        saved = audit.load(prior)
        check_controls(saved, historical=False)
        if (saved['benchmarks'] != benchmarks or saved['exp_id'] != args.exp
                or len(set(saved['schedule'])) != 114 or len(saved['schedule']) != 114):
            raise SystemExit('既有排期不匹配，换标签启动新批次。')
    if args.summary_only:
        if not prior.exists():
            raise SystemExit('找不到排期。')
        summarize(args.exp, benchmarks, history)
        return 0
    overrides = [key for key in ('CFU_AGENT_OUTPUT_RESERVE', 'CFU_AGENT_STREAM_LLM', 'CFU_AGENT_IR_FEATURES')
                 if os.environ.get(key)]
    if overrides:
        raise SystemExit('请先取消会改变历史配置的环境变量：' + ', '.join(overrides))
    config = Path('agents/llm_configs') / f'{MODEL}.json'
    if hashlib.sha256(config.read_bytes()).hexdigest() != source['configs'][MODEL]['base_sha256']:
        raise SystemExit('Qwen 基础配置与 A2 不同，请核对后再运行。')
    if not args.dry_run:
        missing = [cmd for cmd in ('sbt', 'java', 'vivado', 'verilator', 'riscv64-unknown-elf-gcc')
                   if not shutil.which(cmd)]
        if missing:
            raise SystemExit('mico_env 缺少工具：' + ', '.join(missing))
    if prior.exists() and not saved.get('stop_on_deadline'):
        archive = prior.with_name('experiment.before-fast-resume.yaml')
        if not archive.exists():
            shutil.copy2(prior, archive)
    argv = ['--exp-id', args.exp, '--stop-on-deadline', '--layers', ','.join(layers.ISA_PAIR), '--benchmarks', ','.join(benchmarks),
            '--max-conformance-runs', '5', '--sbt-lock', '--sbt-lock-timeout', '14400']
    for key, value in CONTROLS.items():
        argv.extend(['--' + key.replace('_', '-'), ','.join(value) if isinstance(value, list) else str(value)])
    if args.dry_run:
        argv.append('--dry-run')
    print('6 路并发；首次验收即停；墙钟超时不重试。主结果仅使用 deadline 口径。', flush=True)
    code = cli.main([*argv, '--', *COMMON, '--stop-at-first-accept', *COST])
    if code == 0 and not args.dry_run:
        summarize(args.exp, benchmarks, history)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
