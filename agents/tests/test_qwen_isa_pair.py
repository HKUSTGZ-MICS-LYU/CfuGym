"""Offline checks for the two-arm Qwen launcher and archived A2 join."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agents.cfu_design_agent import cli as agent_cli
from agents.experiments import qwen_isa_pair as pair
from agents.experiments.harness import cli, execution, experiment, layers, naming, scheduling


class QwenPairTest(unittest.TestCase):
    def test_resume_rejects_protocol_switch_and_watchdog_drift(self):
        old = {'jobs': 6}
        with patch.dict(os.environ, CFU_ISOLATED_SIM='0'):
            experiment.check_sim_resume(old)
        with patch.dict(os.environ, CFU_ISOLATED_SIM='1', CFU_SIM_SLOTS='2', CFU_SIM_WALL_SECONDS='900'):
            with self.assertRaisesRegex(SystemExit, 'simulation protocol mismatch'):
                experiment.check_sim_resume(old)
            saved = {'sim_protocol': experiment.isolated_sim.protocol()}
            experiment.check_sim_resume(saved)
            os.environ['CFU_SIM_WALL_SECONDS'] = '600'
            with self.assertRaisesRegex(SystemExit, 'simulation protocol mismatch'):
                experiment.check_sim_resume(saved)

    def test_paired_schedule_and_actual_agent_flags(self):
        arms = layers.resolve_layers('a0,a1')
        for invalid in ('a0', 'a1,l1-isa', 'a0,a1,full'):
            with self.assertRaises(SystemExit):
                layers.resolve_layers(invalid)
        jobs = scheduling.expand_matrix([pair.MODEL], [str(i) for i in range(19)], 3, arms, ['spinal'])
        ordered = scheduling.schedule_jobs(jobs, 114514)
        self.assertEqual(len({naming.job_run_name(j, 'batch', 5) for j in ordered}), 114)
        for idx in range(0, 114, 2):
            a, b = ordered[idx:idx+2]
            self.assertEqual((a['benchmark'], a['repeat']), (b['benchmark'], b['repeat']))
            self.assertEqual({a['layer'], b['layer']}, {'a0', 'a1'})
        self.assertEqual(sum(j['layer'] == 'a0' for j in ordered[::2]), 29)
        for job in ordered[:2]:
            argv = execution.agent_script_args('config', 'crc32', 'test', 5, job['visibility'], 'on',
                                               layers.job_run_flags(job), pair.COMMON + pair.COST, 'spinal')
            args = agent_cli.build_parser().parse_args(argv[1:])
            self.assertEqual(args.no_isa_contract, job['layer'] == 'a0')
            self.assertFalse(args.no_llvm_ir or args.no_conformance)
            self.assertTrue(args.loop_optimize)
            self.assertEqual((args.visibility, args.conformance_mode), ('extended', 'off'))

    def test_resume_preserves_timeout_and_completed_retry(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = cli.build_parser().parse_args(['--exp-id', 'batch'])
            opts.workdir = root
            job = scheduling.expand_matrix([pair.MODEL], ['crc32'], 1, layers.ISA_PAIR, ['spinal'])[0]
            job['ablation_scheme'] = layers.ISA_PAIR_SCHEME
            for i in (0, 1):
                run = root / 'runs' / naming.job_run_name(job, 'batch', 5, i)
                run.mkdir(parents=True)
                record = dict(status='failed' if not i else 'complete', terminal=True,
                              infra=dict(infra=not i, infra_reason='harness wall-clock timeout' if not i else ''))
                (run / 'record.json').write_text(json.dumps(record))
            with patch.object(execution, 'run_logged', side_effect=AssertionError('replayed attempt')):
                saved = execution.execute_one(job, opts, root, {pair.MODEL: {'config': 'test'}}, None, {})
            self.assertEqual([r['status'] for r in saved], ['failed', 'complete'])
            self.assertEqual(pair.audit.select_attempt(list(enumerate(saved)), True)[0], 0)
            self.assertEqual(pair.audit.select_attempt(list(enumerate(saved)), False)[0], 1)
            opts.stop_on_deadline = True
            with patch.object(execution, 'run_logged', side_effect=AssertionError('replayed attempt')):
                strict = execution.execute_one(job, opts, root, {pair.MODEL: {'config': 'test'}}, None, {})
            self.assertEqual(strict, saved[:1])

    def test_live_deadline_stops_but_transport_error_retries(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = cli.build_parser().parse_args(['--exp-id', 'batch', '--stop-on-deadline', '--infra-backoff', '0'])
            opts.workdir = root
            job = scheduling.expand_matrix([pair.MODEL], ['crc32'], 1, layers.ISA_PAIR, ['spinal'])[0]
            records = [dict(status='failed', infra=dict(infra=True, infra_reason=reason))
                       for reason in ('transport', 'harness wall-clock timeout')]
            with patch.object(execution, 'run_logged', side_effect=[{'wall_seconds': 1}, {'wall_seconds': 10800, 'timed_out': True}]), \
                    patch.object(execution.collection, 'collect_record', side_effect=records), \
                    patch.object(execution.collection, 'save_record'):
                saved = execution.execute_one(job, opts, root, {pair.MODEL: {'config': 'test'}}, None, {})
            self.assertEqual(saved, records)

    def test_preflight_failure_stops_before_launch(self):
        with TemporaryDirectory() as tmp:
            opts = cli.build_parser().parse_args(['--exp-id', 'batch'])
            opts.exp_dir_ref = opts.workdir = Path(tmp)
            (opts.workdir / 'preflight').mkdir()
            (opts.workdir / 'preflight/test.out').write_text('api-status=FAILED')
            with patch.object(execution, 'run_logged', return_value={'exit_code': 1}):
                with self.assertRaisesRegex(SystemExit, 'preflight failed'):
                    execution.preflight(opts, {'test': {'config': 'test'}}, None, {})

    def test_merged_summary_checks_cells_and_keeps_arms_separate(self):
        benchmarks = [str(i) for i in range(19)]
        rows = [dict(benchmark=b, repeat=r, policy='deadline', accept_at_1=0, accept_at_3=1, accept_at_5=1)
                for b in benchmarks for r in range(1, 4)]
        with self.assertRaises(SystemExit):
            pair.check_cells(rows[:-1] + [rows[0]], benchmarks)
        history = [dict(arm='a2', **r) for r in rows]
        with TemporaryDirectory() as tmp, patch.object(pair, 'ROOT', Path(tmp)), \
                patch.object(pair.audit, 'rows', return_value=rows):
            (Path(tmp) / 'batch').mkdir()
            pair.summarize('batch', benchmarks, history)
            with (Path(tmp) / 'batch/results/accept.csv').open() as f:
                summary = list(csv.DictReader(f))
            self.assertEqual(len(summary), 3)
            self.assertEqual({r['arm'] for r in summary}, {'a0', 'a1', 'a2'})
            self.assertTrue(all(r['n'] == r['accept_at_5'] == '57' for r in summary))
