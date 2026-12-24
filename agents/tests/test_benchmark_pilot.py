"""Offline contracts for the Embench pilot; never contact a model or start EDA."""

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from agents.cfu_design_agent.runtime import source_visibility, tools
from cfubench import __main__ as cli, broker, docker_grade, embench, grading, opencode, platform_snapshot, runs


class PilotTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        patch = mock.patch.object(runs, 'RUNS', self.base / 'runs')
        patch.start()
        self.addCleanup(patch.stop)

    def prepare(self, name='crc32', lang='verilog', backend='yosys'):
        task = embench.Task(name, lang, backend)
        return runs.prepare(task, f'{name}_{lang}_{backend}')[0]

    @staticmethod
    def edit(root):
        work = root / 'work'
        # This deliberately inadequate candidate is only for testing collection.
        for file in (work / 'design').iterdir():
            if 'Lib' not in file.name:
                with file.open('a') as f:
                    f.write('\n# edit\n' if file.suffix == '.py' else '\n// edit\n')
        src = work / 'src/crc_32.c'
        src.write_text(src.read_text().replace('UPDC32 (buf[i], oldcrc32)',
                                                'cfu_compute(buf[i], oldcrc32)'))

    def test_catalog_and_verifier_roundtrip(self):
        self.assertEqual(len(set(embench.TASKS)), 19)
        for name in embench.TASKS:
            with self.subTest(name=name):
                root = self.prepare(name)
                original, _ = embench.Task(name, 'verilog', 'yosys').sources()
                for key, value in original.items():
                    if key.endswith('.c'):
                        text = (root / 'work' / key).read_text()
                        self.assertEqual(embench.restore_source(value, text), value)
                        for a, b in source_visibility.verifier_body_ranges(text):
                            self.assertEqual(text[a:b].strip(), source_visibility.MARKER)
                self.assertFalse((root / 'work/support/huffbench_harness.c').exists())

    def test_mini_preset_matches_original_cfugym_subset_and_list_cli(self):
        self.assertEqual(embench.MINI_WEIGHTS, {
            'nettle-sha256': 4,
            'tarfind': 5,
            'wikisort': 3,
            'xgboost': 5,
            'picojpeg': 2,
        })
        self.assertEqual(embench.preset_tasks('mini'), tuple(embench.MINI_WEIGHTS))
        self.assertEqual(embench.preset_weights('mini'), embench.MINI_WEIGHTS)
        self.assertEqual(embench.preset_tasks('full'), embench.TASKS)
        self.assertIsNone(embench.preset_weights('full'))
        with self.assertRaises(ValueError):
            embench.preset_tasks('missing')
        full = cli.dispatch(cli.parser().parse_args(['list']))
        self.assertEqual(full['tasks'], embench.TASKS)
        self.assertEqual(full['presets']['mini']['tasks'], list(embench.MINI_TASKS))
        self.assertEqual(full['presets']['mini']['weights'], embench.MINI_WEIGHTS)
        mini = cli.dispatch(cli.parser().parse_args(['list', '--preset', 'mini']))
        self.assertEqual(mini['preset'], 'mini')
        self.assertEqual(mini['tasks'], list(embench.MINI_TASKS))
        self.assertEqual(mini['weights'], embench.MINI_WEIGHTS)

    def test_tflm_preset_uses_existing_public_view_and_profile(self):
        from agents.cfu_design_agent.benchmark import embench_instrument
        from cfubench import benchmark

        tasks = embench.preset_tasks('tflm')
        mini = embench.preset_tasks('tflm-mini')
        self.assertEqual(len(set(tasks)), 15)
        self.assertEqual(mini, ('tflm-fc-w4a8', 'tflm-dwconv3x3-int8', 'tflm-bmm-qk-int8',
                                'tflm-softmax-int8', 'tflm-rfft-int16'))
        self.assertTrue(set(mini) < set(tasks))
        self.assertTrue(set(tasks).isdisjoint(embench.preset_tasks('full')))
        for preset, names in [('tflm', tasks), ('tflm-mini', mini)]:
            for flags in (['--preset', preset], ['--tasks', ','.join(names)]):
                args = cli.parser().parse_args(['benchmark', *flags])
                self.assertEqual(benchmark.select_tasks(args)[1:], (list(names), None))
        for name in tasks:
            with self.subTest(name=name):
                private, headers = embench.Task(name, 'verilog', 'yosys').sources()
                self.assertIn('src/tflm_cases.h', headers)
                public = embench.public_view(private)
                sources = {k: v for k, v in private.items() if k.endswith('.c')}
                self.assertTrue(any(source_visibility.MARKER in public[k] for k in sources))
                for key, source in sources.items():
                    self.assertEqual(embench.restore_source(source, public[key]), source)
                plan = embench_instrument.default_plan(sources)
                self.assertTrue(any(p['kind'] == 'function' and 'benchmark' not in p['function']
                                    and p['function'] not in ('warm_caches', 'generate') for p in plan))

    def test_run_and_grade_seals_then_grades_in_one_command(self):
        platform = self.base / 'platform'
        platform.mkdir()
        order = []
        report = {'evaluation_id': 'bench_cascade', 'status': 'passed',
                  'candidate_digest': 'sha256:candidate', 'gates': {}}
        args = cli.parser().parse_args([
            'run-and-grade', '--task', 'crc32', '--hw-lang', 'verilog',
            '--model', 'local/fake', '--image', 'cfubench/solver:test',
            '--run-id', 'cascade-demo', '--grade-timeout', '1800',
        ])

        def run_agent(root, instruction, round_args, cfg, platform_repo=None, image=None):
            order.append(('run', root.name))

        def seal(root, *, require_agent=True):
            order.append(('seal', root.name))
            return {'candidate_digest': 'sha256:candidate'}

        def grade(root, **kwargs):
            order.append(('grade', root.name))
            self.assertEqual(kwargs['image'], 'sha256:image')
            self.assertEqual(kwargs['grade_timeout'], 1800)
            self.assertFalse(kwargs['allow_platform_drift'])
            return report

        with mock.patch.object(platform_snapshot, 'ensure_snapshot',
                               return_value=SimpleNamespace(digest='sha256:fixture', root=platform)), \
             mock.patch.object(opencode, 'docker_image_digest', return_value='sha256:image'), \
             mock.patch.object(cli, 'run_managed', side_effect=run_agent), \
             mock.patch.object(runs, 'seal', side_effect=seal), \
             mock.patch.object(docker_grade, 'grade', side_effect=grade):
            result = cli.dispatch(args)
        self.assertEqual(order, [
            ('run', 'cascade-demo'), ('seal', 'cascade-demo'), ('grade', 'cascade-demo'),
        ])
        self.assertEqual(result['run_id'], 'cascade-demo')
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['result'], str(runs.run_dir('cascade-demo') / 'bench_cascade.json'))

    def test_run_and_grade_soft_lands_on_budget_or_timeout(self):
        platform = self.base / 'platform'
        platform.mkdir(exist_ok=True)
        for trigger in ('budget_exhausted', 'timeout'):
            with self.subTest(trigger=trigger):
                run_id = f'soft-{trigger}'
                args = cli.parser().parse_args([
                    'run-and-grade', '--task', 'crc32', '--hw-lang', 'verilog',
                    '--model', 'local/fake', '--image', 'cfubench/solver:test',
                    '--run-id', run_id, '--grade-timeout', '1800',
                ])
                seen = {}

                def run_agent(root, instruction, round_args, cfg=None,
                              platform_repo=None, image=None):
                    self.edit(root)
                    if trigger == 'budget_exhausted':
                        (root / 'agent.json').write_text(json.dumps(
                            {'status': 'agent_error', 'exit_code': 137}
                        ))
                        (root / 'llm_usage.json').write_text(json.dumps({
                            'usage': {
                                'budget_exhausted': True,
                                'exhausted_reason': 'max_total_tokens reached (20034257/20000000)',
                            },
                        }))
                        raise RuntimeError(
                            'LLM budget exhausted: max_total_tokens reached '
                            '(20034257/20000000)'
                        )
                    (root / 'agent.json').write_text(json.dumps({
                        'status': 'timeout', 'exit_code': None,
                    }))
                    raise ValueError('OpenCode timeout; inspect private logs')

                def grade(root, **kwargs):
                    seen['kwargs'] = kwargs
                    return {
                        'evaluation_id': 'bench_soft_landing',
                        'status': 'passed',
                        'candidate_digest': 'sha256:candidate',
                        'gates': {},
                    }

                with mock.patch.object(
                    platform_snapshot, 'ensure_snapshot',
                    return_value=SimpleNamespace(digest='sha256:fixture', root=platform),
                ), mock.patch.object(
                    opencode, 'docker_image_digest', return_value='sha256:image'
                ), mock.patch.object(
                    cli, 'run_managed', side_effect=run_agent
                ), mock.patch.object(
                    docker_grade, 'grade', side_effect=grade
                ):
                    result = cli.dispatch(args)
                provenance = seen['kwargs']['provenance']
                self.assertEqual(provenance['grade_trigger'], trigger)
                self.assertTrue(provenance['forced_grade'])
                if trigger == 'budget_exhausted':
                    self.assertTrue(provenance['budget_exhausted'])
                else:
                    self.assertNotIn('budget_exhausted', provenance)
                self.assertEqual(result['status'], 'passed')
                self.assertTrue(result['forced_grade'])
                self.assertEqual(result['grade_trigger'], trigger)
                root = runs.run_dir(run_id)
                self.assertTrue((root / 'submission.json').is_file())

    def test_soft_landing_invalid_workspace_is_not_graded(self):
        platform = self.base / 'platform-soft-invalid'
        platform.mkdir()
        args = cli.parser().parse_args([
            'run-and-grade', '--task', 'crc32', '--hw-lang', 'verilog',
            '--model', 'local/fake', '--image', 'cfubench/solver:test',
            '--run-id', 'soft-invalid', '--grade-timeout', '1800',
        ])

        def run_agent(root, instruction, round_args, cfg=None,
                      platform_repo=None, image=None):
            (root / 'agent.json').write_text(json.dumps({'status': 'agent_error'}))
            (root / 'llm_usage.json').write_text(json.dumps({
                'usage': {'budget_exhausted': True},
            }))
            raise RuntimeError('LLM budget exhausted: max_total_tokens reached')

        with mock.patch.object(
            platform_snapshot, 'ensure_snapshot',
            return_value=SimpleNamespace(digest='sha256:fixture', root=platform),
        ), mock.patch.object(
            opencode, 'docker_image_digest', return_value='sha256:image'
        ), mock.patch.object(
            cli, 'run_managed', side_effect=run_agent
        ), mock.patch.object(
            docker_grade, 'grade'
        ) as grade:
            with self.assertRaisesRegex(ValueError, 'soft landing seal failed after budget_exhausted'):
                cli.dispatch(args)
        grade.assert_not_called()
        self.assertFalse((runs.run_dir('soft-invalid') / 'submission.json').exists())

    def test_run_and_grade_requires_image_and_maps_sim_environment(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.parser().parse_args(['run-and-grade', '--task', 'crc32', '--model', 'local/fake'])
        args = cli.parser().parse_args([
            'run-and-grade', '--task', 'crc32', '--model', 'local/fake', '--image', 'img',
            '--sim-slots', '3', '--sim-wall-seconds', '90', '--vivado-slots', '2',
        ])
        with mock.patch.dict(os.environ, CFU_SIM_SLOTS='7', CFU_VIVADO_SLOTS='4'):
            with cli.grade_environment(args):
                self.assertEqual((os.environ['CFU_ISOLATED_SIM'], os.environ['CFU_SIM_SLOTS'],
                                  os.environ['CFU_SIM_WALL_SECONDS'], os.environ['CFU_VIVADO_SLOTS']),
                                 ('1', '3', '90', '2'))

    def test_language_and_backend_matrix(self):
        for lang in embench.LANGUAGES:
            for backend in embench.BACKENDS:
                with self.subTest(lang=lang, backend=backend):
                    root = self.prepare(lang=lang, backend=backend)
                    self.edit(root)
                    receipt = runs.seal(root)
                    self.assertEqual(runs.seal(root), receipt)
                    task, _, files = runs.replay(root)
                    self.assertEqual((task.hw_lang, task.cost_backend), (lang, backend))
                    self.assertEqual({Path(k).name for k in files if k.startswith('design/')},
                                     {Path(p).name for p in tools.design_source_files(lang)})
                    self.assertNotIn(source_visibility.MARKER, files['src/crc_32.c'])

    def test_reject_invalid_tree_and_verifier_edits(self):
        root = self.prepare()
        with self.assertRaises(ValueError):
            runs.seal(root)
        self.edit(root)
        work = root / 'work'
        src = work / 'src/crc_32.c'
        original = src.read_text()
        src.write_text(original.replace(source_visibility.MARKER, 'return 1;'))
        with self.assertRaisesRegex(ValueError, 'verifier'):
            runs.seal(root)
        src.write_text(original)
        (work / 'support/support.h').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'protected'):
            runs.seal(root)
        extra = work / 'src/extra.c'
        extra.touch()
        with self.assertRaisesRegex(ValueError, 'undeclared'):
            runs.seal(root)
        extra.unlink()
        src.unlink()
        src.symlink_to(self.base / 'outside')
        with self.assertRaises(OSError):
            runs.seal(root)
        self.assertFalse((root / 'submission.json').exists())

    def test_replay_ignores_workspace_but_rejects_changed_receipt(self):
        root = self.prepare()
        self.edit(root)
        runs.seal(root)
        (root / 'work/src/crc_32.c').write_text('not the candidate')
        self.assertIn('cfu_compute(', runs.replay(root)[2]['src/crc_32.c'])
        path = root / 'submission.json'
        data = json.loads(path.read_text())
        data['sources']['src/crc_32.c'] += ' '
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'digest'):
            runs.replay(root)

    def test_check_uses_private_workspace_and_no_build(self):
        root = self.prepare()
        self.edit(root)
        runs.seal(root)
        private = self.base / 'private'
        for folder in ('sw/embench', 'benchmarks/embench-iot/support', 'benchmarks/embench-iot/src/crc32'):
            shutil.copytree(embench.ROOT / folder, private / folder)
        for path in (*tools.design_source_files('verilog'), embench.TEMPLATE, 'agents/specs/agent_access_policy.yaml'):
            (private / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(embench.ROOT / path, private / path)
        with mock.patch.object(grading, 'ROOT', private), mock.patch.object(grading, 'evaluate') as execute:
            result = grading.grade(root)
            self.assertEqual(result['status'], 'admitted', result)
            execute.assert_not_called()
            workspace = private / 'agents/generated/runs' / result['evaluation_id'] / 'workspace'
            actual = (workspace / 'embench_crc32/cfu/src/crc_32.c').read_text()
            self.assertIn('verify_benchmark', actual)
            self.assertNotIn(source_visibility.MARKER, actual)
            self.assertIn(source_visibility.MARKER, (root / 'work/src/crc_32.c').read_text())

    def test_failed_agent_cannot_submit(self):
        for status in ('timeout', 'agent_error'):
            with self.subTest(status=status):
                task = embench.Task('crc32', 'verilog', 'yosys')
                root, prompt = runs.prepare(task, status, recipe={'name': 'opencode'})
                self.edit(root)
                def fail(*args, **kwargs):
                    if status == 'timeout':
                        raise opencode.subprocess.TimeoutExpired(args[0], 1)
                    kwargs['stdout'].write(b'{"type":"error"}\n')
                    return opencode.subprocess.CompletedProcess(args[0], 0)
                with mock.patch.object(opencode, 'sandbox', return_value=['fake']), \
                     mock.patch.object(opencode.subprocess, 'run', side_effect=fail), self.assertRaisesRegex(ValueError, status):
                    opencode.solve(root, prompt, binary='fake', model='local/fake', timeout=1,
                                   network=False, config=None)
                with self.assertRaisesRegex(ValueError, 'did not finish'):
                    runs.seal(root)
                self.assertFalse((root / 'submission.json').exists())

    def test_plan_first_runs_plan_then_build_in_same_session(self):
        root = self.base / 'plan-run'
        root.mkdir()
        calls = []

        def fake_run(argv, **kwargs):
            calls.append(argv)
            kwargs['stdout'].write((
                json.dumps({'type': 'step_start', 'sessionID': 'ses_plan_test'}) + '\n'
            ).encode())
            return SimpleNamespace(returncode=0)

        with mock.patch.object(opencode, 'sandbox', return_value=['fake']) as sandbox, \
             mock.patch.object(opencode.subprocess, 'run', side_effect=fake_run):
            opencode.solve(root, 'TASK INSTRUCTION', binary='fake', model='local/fake',
                           timeout=10, network=False, config=None, plan_first=True)
        self.assertEqual(len(sandbox.call_args_list), 2)
        plan_call, build_call = sandbox.call_args_list
        self.assertEqual(plan_call.kwargs['home'], root / 'home')
        self.assertTrue(plan_call.kwargs['read_only'])
        self.assertIsNone(plan_call.kwargs['control_socket'])
        self.assertEqual(build_call.kwargs['home'], root / 'home')
        self.assertFalse(build_call.kwargs['read_only'])
        self.assertTrue((root / 'home').is_dir())

        self.assertEqual(len(calls), 2)
        plan_argv, build_argv = calls
        self.assertEqual(plan_argv[plan_argv.index('--agent') + 1], 'plan')
        self.assertIn('PLAN PHASE ONLY', plan_argv[-1])
        self.assertIn('TASK INSTRUCTION', plan_argv[-1])
        self.assertEqual(build_argv[build_argv.index('--agent') + 1], 'build')
        self.assertEqual(build_argv[build_argv.index('--session') + 1], 'ses_plan_test')
        self.assertEqual(build_argv[-1], opencode.BUILD_PHASE_PROMPT)
        events = (root / 'events.jsonl').read_text().splitlines()
        self.assertEqual(len(events), 2)
        agent = json.loads((root / 'agent.json').read_text())
        self.assertEqual(agent['status'], 'completed')
        self.assertTrue(agent['plan_first'])
        self.assertEqual(agent['plan_status'], 'completed')
        self.assertEqual(agent['plan_session_id'], 'ses_plan_test')

    def test_plan_first_stops_when_plan_phase_errors(self):
        root = self.base / 'plan-error-run'
        root.mkdir()
        calls = []

        def fake_run(argv, **kwargs):
            calls.append(argv)
            kwargs['stdout'].write(
                b'{"type":"error","sessionID":"ses_plan_error"}\n'
            )
            return SimpleNamespace(returncode=0)

        with mock.patch.object(opencode, 'sandbox', return_value=['fake']), \
             mock.patch.object(opencode.subprocess, 'run', side_effect=fake_run), \
             self.assertRaisesRegex(ValueError, 'agent_error'):
            opencode.solve(root, 'TASK', binary='fake', model='local/fake', timeout=10,
                           network=False, config=None, plan_first=True)
        self.assertEqual(len(calls), 1)
        agent = json.loads((root / 'agent.json').read_text())
        self.assertEqual((agent['status'], agent['plan_status']), ('agent_error', 'agent_error'))

    def test_plan_first_cli_flag_is_available_on_all_solver_commands(self):
        cases = (
            ['run', '--task', 'crc32', '--plan-first'],
            ['run', '--task', 'crc32', '--plan-first', '--image', 'img'],
            ['run-and-grade', '--task', 'crc32', '--image', 'img', '--plan-first'],
            ['benchmark', '--plan-first'],
            ['repair', '--task', 'crc32', '--image', 'img', '--plan-first'],
        )
        for argv in cases:
            with self.subTest(argv=argv):
                self.assertTrue(cli.parser().parse_args(argv).plan_first)

    def test_task_and_plan_prompts_document_verification_and_submit_contract(self):
        task = embench.Task('crc32', 'verilog', 'yosys')
        text = task.instruction(
            ['design/AgentCfuVerilog.v', 'src/crc_32.c'],
            scratch='/scratch',
            self_test='Run `selftest --task crc32 --hw-lang verilog --frequency-mhz 100`.',
        )
        for phrase in (
            'Goal: design and implement a general RISC-V CFU',
            'Inspect and Analyze the workload',
            'official hidden verifier must pass',
            'Both the hardware design and the workload source must change',
            'Do not leave an unsealed candidate',
            'A sealed submission is required for scoring',
            'ONLY ONE official submission',
            'host soft landing',
            'strong PPA design',
            'Use /scratch for scratch files',
            'public verifier stub',
            'Yosys generic cells are ≤ 100000',
            'Task score = `100 × (1 − 1/speedup) / (1 + cells / 100000)`',
            'Embench-Mini: nettle-sha256 4, tarfind 5, wikisort 3, xgboost 5, picojpeg 2',
            'time, token and cost budgets do not enter CFU Score',
        ):
            self.assertIn(phrase, text)
        self.assertNotIn('selftest --mode timing', text)
        self.assertNotIn('bench timing', text)
        vivado = embench.Task('crc32', 'verilog', 'vivado').instruction(
            ['design/AgentCfuVerilog.v', 'src/crc_32.c'],
            scratch='/scratch',
        )
        self.assertNotIn('generic cells on vivado', vivado)
        for phrase in (
            'Yosys precheck must stay within 100000 generic cells',
            'post-route setup/hold timing, routing and DRC close',
            'effective_speedup = (reference_cycles / cfu_cycles) × min(Fmax / Fref, 1.10)',
            'Area Score = 100 × (0.4×LUT/141000',
            'task score = `100 × max(0, 1 − 1/effective_speedup) / (1 + Area Score / 10)`',
            'selftest --mode timing',
            'bench timing',
            'timeout up to 240s',
        ):
            self.assertIn(phrase, vivado)
        self.assertNotIn('multi-round evaluation', text)
        round1 = task.instruction(
            ['design/AgentCfuVerilog.v', 'src/crc_32.c'],
            scratch='/scratch', round_number=1, max_rounds=3,
        )
        self.assertIn('round 1 of 3 (2 submission round(s) remain after this round', round1)
        self.assertNotIn('ONLY ONE official submission', round1)
        round3 = task.instruction(
            ['design/AgentCfuVerilog.v', 'src/crc_32.c'],
            scratch='/scratch', round_number=3, max_rounds=3,
        )
        self.assertIn('FINAL round of a multi-round evaluation: round 3 of 3 (0 submission rounds remain', round3)
        self.assertIn('Inspect and Analyze the workload', opencode.PLAN_PHASE_PREFIX)
        self.assertIn('both hardware and workload changes', opencode.BUILD_PHASE_PROMPT)

    def test_grade_requires_explicit_trust_and_valid_id(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(['grade', 'foo'])
        for name in ('../other', '', '/tmp/foo', 'a.b'):
            with self.assertRaises(ValueError):
                runs.run_dir(name)
        with self.assertRaises(ValueError):
            embench.Task('popcount-hamming', 'verilog', 'yosys')

    def test_grade_rejects_platform_snapshot_drift(self):
        root = self.base / 'drift'
        root.mkdir()
        task = embench.Task('crc32', 'verilog', 'yosys')
        (root / 'task.json').write_text(json.dumps({
            'platform': {'manifest_digest': 'sha256:old'},
        }))
        receipt = {'candidate_digest': 'sha256:candidate', 'task_digest': 'sha256:task'}
        with mock.patch.object(grading.runs, 'replay', return_value=(task, receipt, {})), \
             mock.patch.object(grading.platform_snapshot, 'ensure_snapshot',
                               return_value=SimpleNamespace(digest='sha256:new')):
            with self.assertRaisesRegex(ValueError, 'platform snapshot changed'):
                grading.grade(root, execute=True)
        with mock.patch.object(grading.runs, 'replay', return_value=(task, receipt, {})), \
             mock.patch.object(grading, '_check_state',
                               side_effect=grading.InvalidSubmission('stop')):
            report = grading.grade(root, execute=True, allow_platform_drift=True)
        self.assertEqual(report['status'], 'invalid')

    def test_grade_keeps_soft_landing_provenance_in_report(self):
        root = self.prepare()
        self.edit(root)
        runs.seal(root)
        provenance = {
            'budget_exhausted': True,
            'forced_grade': True,
            'grade_trigger': 'budget_exhausted',
        }
        with mock.patch.object(
            grading, '_check_state', side_effect=grading.InvalidSubmission('invalid')
        ):
            report = grading.grade(root, provenance=provenance)
        self.assertEqual(report['status'], 'invalid')
        self.assertTrue(report['budget_exhausted'])
        self.assertTrue(report['forced_grade'])
        self.assertEqual(report['grade_trigger'], 'budget_exhausted')
        saved = json.loads(Path(
            root / f"{report['evaluation_id']}.json"
        ).read_text())
        self.assertEqual(saved['grade_trigger'], 'budget_exhausted')

    def test_control_broker_check_then_submit_freezes_answer(self):
        root = self.prepare()
        with broker.ControlBroker(root) as control:
            env = dict(os.environ, CFUBENCH_CONTROL_SOCK=str(control.socket_path))

            def bench(*args):
                return subprocess.run([sys.executable, str(control.client_path), *args],
                                      env=env, text=True, capture_output=True, timeout=20)

            result = bench("check")
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("invalid", result.stdout)
            self.assertFalse((root / "submission.json").exists())
            self.edit(root)
            result = bench("check")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("admitted", result.stdout)
            self.assertFalse((root / "submission.json").exists())
            self.assertTrue(list((root / "checks").glob("check_*.json")))
            first = bench("submit")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            sealed = json.loads((root / "submission.json").read_text())
            self.assertIn(sealed["receipt"]["candidate_digest"], first.stdout)
            # Later edits cannot replace an explicitly sealed answer.
            (root / "work/src/crc_32.c").write_text("mutated after submit")
            again = bench("submit")
            self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
            self.assertEqual(json.loads((root / "submission.json").read_text()), sealed)
            self.assertEqual(bench("check").returncode, 0)
        self.assertIsNone(control.socket_path)

    def test_timing_probe_is_budgeted_and_quota_limited(self):
        root = self.base / 'timing-broker'
        (root / 'scratch/hw_out/rtl').mkdir(parents=True)
        (root / 'scratch/hw_out/rtl/AgentCfu.v').write_text('module AgentCfu; endmodule\n')
        (root / 'task.json').write_text(json.dumps({'task': {
            'cost_backend': 'vivado', 'fpga_part': 'xcau25p-ffvb676-2-e',
            'target_frequency_mhz': 100.0, 'vivado_threads': 4,
        }}))
        calls = []
        def runner(task, files, timeout):
            calls.append((task['fpga_part'], [p.name for p in files], timeout))
            return {
                'schema': 'cfubench-vivado-ooc/1', 'status': 'ok',
                'timing_closed': True, 'setup_slack_ns': 1.25, 'hold_slack_ns': 0.05,
                'lut': 100, 'ff': 200, 'bram_36k': 0, 'dsp': 0,
            }
        control = broker.ControlBroker(root, timeout_s=3600, timing_runner=runner)
        reply = control.handle({'action': 'timing'})
        self.assertTrue(reply['ok'])
        self.assertEqual(reply['probe'], 'vivado_ooc')
        self.assertEqual(reply['evidence']['setup_slack_ns'], 1.25)
        self.assertEqual(calls[0][0], 'xcau25p-ffvb676-2-e')
        again = control.handle({'action': 'timing'})
        self.assertEqual(again['status'], 'timing_probe_quota_exhausted')
        records = json.loads((root / 'timing_probes.json').read_text())
        self.assertEqual(len(records), 1)

        short = self.base / 'timing-budget'
        (short / 'scratch/hw_out/rtl').mkdir(parents=True)
        (short / 'scratch/hw_out/rtl/AgentCfu.v').write_text('module AgentCfu; endmodule\n')
        (short / 'task.json').write_text((root / 'task.json').read_text())
        control = broker.ControlBroker(short, timeout_s=100, timing_runner=runner)
        reply = control.handle({'action': 'timing'})
        self.assertEqual(reply['status'], 'timing_probe_budget_exhausted')
        self.assertEqual(len(calls), 1)

    @unittest.skipUnless(shutil.which("bwrap"), "requires Linux bubblewrap")
    def test_opencode_can_check_and_submit_in_sandbox(self):
        binary = self.base / "fake-opencode-broker"
        binary.write_text('''#!/bin/sh
set -eu
test "$6" = --model
test "$7" = local/fake
if bench check >/dev/null; then
  echo "empty workspace unexpectedly admitted" >&2
  exit 12
fi
echo '// edit' >> design/AgentCfuVerilog.v
sed -i 's/UPDC32 (buf\\[i\\], oldcrc32)/cfu_compute(buf[i], oldcrc32)/' src/crc_32.c
bench check >/dev/null
bench submit >/dev/null
echo '{"type":"finish"}'
''')
        binary.chmod(0o700)
        args = cli.parser().parse_args([
            "run", "--task", "crc32", "--run-id", "broker-wired", "--hw-lang", "verilog",
            "--model", "local/fake", "--opencode-bin", str(binary),
        ])
        platform = self.base / "platform"
        platform.mkdir()
        (platform / "cpu").mkdir()
        (platform / "cpu/MiCoSoc.scala").write_text("// fixture\n")
        (platform / "ext/SpinalHDL").mkdir(parents=True)
        (platform / "ext/SpinalHDL/core.scala").write_text("// fixture\n")
        with mock.patch.object(platform_snapshot, "ensure_snapshot",
                               return_value=SimpleNamespace(digest="sha256:fixture", root=platform)), \
             mock.patch.dict(os.environ, FAKE_PRIVATE_TOKEN="forbidden"):
            result = cli.dispatch(args)
        self.assertEqual(result["status"], "sealed")
        root = runs.run_dir("broker-wired")
        self.assertTrue((root / "submission.json").exists())
        self.assertTrue(list((root / "checks").glob("check_*.json")))

    def test_grade_concurrency_flags_map_to_worker_environment(self):
        base = ['grade', 'crc32', '--trusted-local']
        with mock.patch.dict(os.environ, CFU_SIM_SLOTS='7', CFU_VIVADO_SLOTS='4'):
            with cli.grade_environment(cli.parser().parse_args(base)):
                self.assertEqual(os.environ['CFU_ISOLATED_SIM'], '1')
                self.assertEqual(os.environ['CFU_SIM_SLOTS'], '7')
                self.assertEqual(os.environ['CFU_VIVADO_SLOTS'], '4')
            with cli.grade_environment(cli.parser().parse_args(
                    base + ['--sim-slots', '3', '--sim-wall-seconds', '90', '--vivado-slots', '2'])):
                self.assertEqual((os.environ['CFU_SIM_SLOTS'], os.environ['CFU_SIM_WALL_SECONDS'],
                                  os.environ['CFU_VIVADO_SLOTS']), ('3', '90', '2'))
            self.assertEqual(os.environ['CFU_SIM_SLOTS'], '7')
            with self.assertRaisesRegex(ValueError, 'isolated simulation'):
                with cli.grade_environment(cli.parser().parse_args(
                        base + ['--no-isolated-sim', '--sim-slots', '2'])):
                    pass

    @unittest.skipUnless(shutil.which('bwrap'), 'requires Linux bubblewrap')
    def test_isolated_opencode_stub(self):
        binary = self.base / 'fake-opencode'
        binary.write_text('''#!/bin/sh
set -eu
test "$1" = run && test "$2" = --standalone && test "$6" = --model || exit 13
test "$7" = local/fake
test "$PWD" = /work
test -z "${FAKE_PRIVATE_TOKEN-}" && test ! -e /work/../recipe.json || exit 14
test ! -e /work/.git
echo '// edit' >> design/AgentCfuVerilog.v
echo '// edit' >> src/crc_32.c
echo '{"type":"finish"}'
''')
        binary.chmod(0o700)
        args = ['run', '--task', 'crc32', '--run-id', 'stub', '--hw-lang', 'verilog',
                '--model', 'local/fake', '--opencode-bin', str(binary)]
        platform = self.base / 'platform'
        platform.mkdir()
        with mock.patch.object(platform_snapshot, 'ensure_snapshot',
                               return_value=SimpleNamespace(digest='sha256:fixture', root=platform)), \
             mock.patch.dict(os.environ, FAKE_PRIVATE_TOKEN='forbidden'):
            result = cli.dispatch(cli.parser().parse_args(args))
        self.assertEqual(result['status'], 'sealed')
        self.assertFalse((runs.run_dir('stub') / 'work/.git').exists())

    @unittest.skipUnless(shutil.which('bwrap'), 'requires Linux bubblewrap')
    def test_platform_sources_are_mounted_read_only(self):
        platform = self.base / 'platform'
        (platform / 'cpu').mkdir(parents=True)
        (platform / 'cpu/MiCoSoc.scala').write_text('// cpu source\n')
        (platform / 'ext/SpinalHDL').mkdir(parents=True)
        (platform / 'ext/SpinalHDL/core.scala').write_text('// spinal source\n')
        binary = self.base / 'fake-opencode-platform'
        binary.write_text('''#!/bin/sh
set -eu
test -r /platform/repo/cpu/MiCoSoc.scala
test -r /platform/repo/ext/SpinalHDL/core.scala
if echo x > /platform/repo/cpu/MiCoSoc.scala 2>/dev/null; then
  echo "platform mount is writable" >&2
  exit 15
fi
echo '// edit' >> design/AgentCfuVerilog.v
echo '// edit' >> src/crc_32.c
echo '{"type":"finish"}'
''')
        binary.chmod(0o700)
        args = cli.parser().parse_args([
            "run", "--task", "crc32", "--run-id", "platform-ro", "--hw-lang", "verilog",
            "--model", "local/fake", "--opencode-bin", str(binary),
        ])
        with mock.patch.object(platform_snapshot, 'ensure_snapshot',
                               return_value=SimpleNamespace(digest='sha256:fixture', root=platform)):
            result = cli.dispatch(args)
        self.assertEqual(result['status'], 'sealed')
        root = runs.run_dir('platform-ro')
        self.assertEqual(json.loads((root / 'task.json').read_text())['platform'],
                         {'manifest_digest': 'sha256:fixture'})

    def test_cost_does_not_upgrade_slow_or_incorrect_design(self):
        for reason in ('speedup_floor', 'result_mismatch', 'passed'):
            with self.subTest(reason=reason), contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(grading, 'reference'))
                for module, fn, key in ((grading.soc, 'generate_soc', 'hw_build'),
                                        (grading.software, 'build_sw', 'sw_build'),
                                        (grading.software, 'simulate', 'sim'),
                                        (grading.cost, 'estimate_cost', 'cost')):
                    gate = {'ok': True}
                    if key == 'sim':
                        gate.update(ok=reason == 'passed', terminal_reason=reason,
                                    performance_valid=reason != 'result_mismatch')
                    step = stack.enter_context(mock.patch.object(module, fn, return_value={'gates': {key: gate}}))
                result = grading.evaluate({})
                self.assertEqual(step.called, reason != 'result_mismatch')
                self.assertEqual(result['status'] == 'passed', reason == 'passed')


class ContinuationNudgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.runs_patch = mock.patch.object(runs, 'RUNS', self.base / 'runs')
        self.runs_patch.start()

    def tearDown(self):
        self.runs_patch.stop()
        self.temp.cleanup()

    def _dummy_sock(self):
        path = self.base / 'control.sock'
        path.write_text('')
        return path

    def test_no_continuation_when_already_submitted(self):
        root = self.base / 'submitted'
        root.mkdir()
        calls = []

        def fake_run(argv, **kwargs):
            calls.append(argv)
            kwargs['stdout'].write(b'{"type":"step_start","sessionID":"ses_done"}\n')
            (root / 'submission.json').write_text('{"receipt":{},"sources":{}}\n')
            return SimpleNamespace(returncode=0)

        check_ready = mock.Mock(return_value=(False, 'should not run'))
        with mock.patch.object(opencode, 'sandbox', return_value=['fake']) as sandbox, \
             mock.patch.object(opencode.subprocess, 'run', side_effect=fake_run):
            opencode.solve(
                root, 'TASK', binary='fake', model='local/fake', timeout=120,
                network=False, config=None, control_socket=self._dummy_sock(),
                max_continuations=2, check_ready=check_ready,
            )
        self.assertEqual(len(calls), 1)
        check_ready.assert_not_called()
        self.assertEqual(sandbox.call_args.kwargs['home'], root / 'home')
        agent = json.loads((root / 'agent.json').read_text())
        self.assertEqual(agent['continuation_count'], 0)
        self.assertEqual(agent['continuation_stop_reason'], 'submitted')
        self.assertEqual(agent['session_id'], 'ses_done')

    def test_no_continuation_when_preview_ready_passes(self):
        root = self.base / 'ready'
        root.mkdir()
        calls = []

        def fake_run(argv, **kwargs):
            calls.append(argv)
            kwargs['stdout'].write(b'{"type":"step_start","sessionID":"ses_ready"}\n')
            return SimpleNamespace(returncode=0)

        with mock.patch.object(opencode, 'sandbox', return_value=['fake']), \
             mock.patch.object(opencode.subprocess, 'run', side_effect=fake_run):
            opencode.solve(
                root, 'TASK', binary='fake', model='local/fake', timeout=120,
                network=False, config=None, control_socket=self._dummy_sock(),
                max_continuations=2, check_ready=lambda: (True, None),
            )
        self.assertEqual(len(calls), 1)
        agent = json.loads((root / 'agent.json').read_text())
        self.assertEqual(agent['continuation_count'], 0)
        self.assertEqual(agent['continuation_stop_reason'], 'workspace_valid')

    def test_nudge_retries_with_reason_and_stops_after_submit(self):
        root = self.base / 'nudge-submit'
        root.mkdir()
        calls = []

        def fake_run(argv, **kwargs):
            calls.append(argv)
            kwargs['stdout'].write(b'{"type":"step_start","sessionID":"ses_retry"}\n')
            if len(calls) == 2:
                (root / 'submission.json').write_text('{"receipt":{},"sources":{}}\n')
            return SimpleNamespace(returncode=0)

        with mock.patch.object(opencode, 'sandbox', return_value=['fake']), \
             mock.patch.object(opencode.subprocess, 'run', side_effect=fake_run):
            opencode.solve(
                root, 'TASK', binary='fake', model='local/fake', timeout=120,
                network=False, config=None, control_socket=self._dummy_sock(),
                max_continuations=2,
                check_ready=lambda: (False, 'co-design requires both hardware and workload changes'),
            )
        self.assertEqual(len(calls), 2)
        second = calls[1]
        self.assertEqual(second[second.index('--session') + 1], 'ses_retry')
        self.assertNotIn('--agent', second)
        self.assertIn('co-design requires both hardware and workload changes', second[-1])
        self.assertIn('bench submit', second[-1])
        agent = json.loads((root / 'agent.json').read_text())
        self.assertEqual(agent['status'], 'completed')
        self.assertEqual(agent['continuation_count'], 1)
        self.assertEqual(agent['continuation_stop_reason'], 'submitted')

    def test_nudge_stops_at_max_continuations(self):
        root = self.base / 'max-cont'
        root.mkdir()
        calls = []

        def fake_run(argv, **kwargs):
            calls.append(argv)
            kwargs['stdout'].write(b'{"type":"step_start","sessionID":"ses_loop"}\n')
            return SimpleNamespace(returncode=0)

        with mock.patch.object(opencode, 'sandbox', return_value=['fake']), \
             mock.patch.object(opencode.subprocess, 'run', side_effect=fake_run):
            opencode.solve(
                root, 'TASK', binary='fake', model='local/fake', timeout=120,
                network=False, config=None, control_socket=self._dummy_sock(),
                max_continuations=2,
                check_ready=lambda: (False, 'co-design requires both hardware and workload changes'),
            )
        self.assertEqual(len(calls), 3)
        agent = json.loads((root / 'agent.json').read_text())
        self.assertEqual(agent['status'], 'completed')
        self.assertEqual(agent['continuation_count'], 2)
        self.assertEqual(agent['continuation_stop_reason'], 'max_continuations')

    def test_nudge_gates_budget_time_session_and_control_socket(self):
        cases = (
            ('budget_exhausted', {'stop_requested': lambda: True, 'timeout': 120}, True, True),
            ('insufficient_time', {'timeout': 10, 'min_continuation_seconds': 30.0}, True, True),
            ('no_session_id', {'timeout': 120}, False, True),
            (None, {'timeout': 120}, True, False),
        )
        for expected_reason, extra_kwargs, emit_sid, with_control in cases:
            with self.subTest(expected_reason=expected_reason):
                root = self.base / f'gate-{expected_reason or "no-control"}'
                root.mkdir()
                calls = []

                def fake_run(argv, **kwargs):
                    calls.append(argv)
                    if emit_sid:
                        kwargs['stdout'].write(b'{"type":"step_start","sessionID":"ses_gate"}\n')
                    else:
                        kwargs['stdout'].write(b'{"type":"finish"}\n')
                    return SimpleNamespace(returncode=0)

                with mock.patch.object(opencode, 'sandbox', return_value=['fake']), \
                     mock.patch.object(opencode.subprocess, 'run', side_effect=fake_run):
                    opencode.solve(
                        root, 'TASK', binary='fake', model='local/fake',
                        network=False, config=None,
                        control_socket=self._dummy_sock() if with_control else None,
                        max_continuations=2,
                        check_ready=lambda: (False, 'missing workload edit'),
                        **extra_kwargs,
                    )
                self.assertEqual(len(calls), 1)
                agent = json.loads((root / 'agent.json').read_text())
                self.assertEqual(agent['continuation_count'], 0)
                self.assertEqual(agent['continuation_stop_reason'], expected_reason)

    def test_plan_first_build_continuation_keeps_build_agent_and_session(self):
        root = self.base / 'plan-cont'
        root.mkdir()
        calls = []
        ready_state = {'ready': False}

        def fake_run(argv, **kwargs):
            calls.append(argv)
            if len(calls) == 1:
                kwargs['stdout'].write(b'{"type":"step_start","sessionID":"ses_plan"}\n')
            elif len(calls) == 2:
                kwargs['stdout'].write(b'{"type":"finish"}\n')
            else:
                kwargs['stdout'].write(b'{"type":"step_start","sessionID":"ses_plan"}\n')
                ready_state['ready'] = True
            return SimpleNamespace(returncode=0)

        with mock.patch.object(opencode, 'sandbox', return_value=['fake']), \
             mock.patch.object(opencode.subprocess, 'run', side_effect=fake_run):
            opencode.solve(
                root, 'TASK', binary='fake', model='local/fake', timeout=120,
                network=False, config=None, control_socket=self._dummy_sock(),
                plan_first=True, max_continuations=2,
                check_ready=lambda: (ready_state['ready'], 'missing workload edit'),
            )
        self.assertEqual(len(calls), 3)
        cont_argv = calls[2]
        self.assertEqual(cont_argv[cont_argv.index('--agent') + 1], 'build')
        self.assertEqual(cont_argv[cont_argv.index('--session') + 1], 'ses_plan')
        self.assertIn('missing workload edit', cont_argv[-1])
        agent = json.loads((root / 'agent.json').read_text())
        self.assertEqual(agent['continuation_count'], 1)
        self.assertEqual(agent['continuation_stop_reason'], 'workspace_valid')
        self.assertEqual(agent['plan_session_id'], 'ses_plan')
        self.assertEqual(agent['session_id'], 'ses_plan')

    def test_continuation_failure_and_timeout_stop_and_clean_container(self):
        for mode in ('nonzero', 'json_error', 'timeout'):
            with self.subTest(mode=mode):
                root = self.base / f'fail-{mode}'
                root.mkdir()
                calls = []

                def fake_run(argv, **kwargs):
                    calls.append(argv)
                    if len(calls) == 1:
                        kwargs['stdout'].write(b'{"type":"step_start","sessionID":"ses_fail"}\n')
                        return SimpleNamespace(returncode=0)
                    if mode == 'timeout':
                        raise opencode.subprocess.TimeoutExpired(argv, 1)
                    if mode == 'json_error':
                        kwargs['stdout'].write(b'{"type":"error","sessionID":"ses_fail"}\n')
                        return SimpleNamespace(returncode=0)
                    return SimpleNamespace(returncode=7)

                expected_status = 'timeout' if mode == 'timeout' else 'agent_error'
                expected_reason = 'timeout' if mode == 'timeout' else 'error'
                with mock.patch.object(opencode, 'docker_sandbox', return_value=['docker-run']), \
                     mock.patch.object(opencode, '_docker_remove') as remove, \
                     mock.patch.object(opencode.subprocess, 'run', side_effect=fake_run), \
                     self.assertRaisesRegex(ValueError, expected_status):
                    opencode.solve(
                        root, 'TASK', binary='fake', model='local/fake', timeout=120,
                        network=False, config=None, image='img',
                        control_socket=self._dummy_sock(),
                        max_continuations=2,
                        check_ready=lambda: (False, 'missing workload edit'),
                    )
                self.assertEqual(len(calls), 2)
                if mode == 'timeout':
                    remove.assert_called_once()
                else:
                    remove.assert_not_called()
                agent = json.loads((root / 'agent.json').read_text())
                self.assertEqual(agent['status'], expected_status)
                self.assertEqual(agent['continuation_count'], 1)
                self.assertEqual(agent['continuation_stop_reason'], expected_reason)

    def test_run_managed_wires_preview_ready_and_recovers_missing_workload_edit(self):
        task = embench.Task('crc32', 'verilog', 'yosys')
        root, instruction = runs.prepare(task, 'managed-nudge', recipe={'name': 'opencode'})
        calls = []

        def fake_run(argv, **kwargs):
            calls.append(argv)
            kwargs['stdout'].write(b'{"type":"step_start","sessionID":"ses_managed"}\n')
            if len(calls) == 1:
                hw = root / 'work/design/AgentCfuVerilog.v'
                hw.write_text(hw.read_text() + '\n// probe edit\n')
            else:
                sw = root / 'work/src/crc_32.c'
                sw.write_text(sw.read_text() + '\n/* cfu call */\n')
            return SimpleNamespace(returncode=0)

        args = SimpleNamespace(
            opencode_bin='fake', model='local/fake', timeout=120, config=None,
            allow_network=False, plan_first=False,
        )
        with mock.patch.object(opencode, 'sandbox', return_value=['fake']), \
             mock.patch.object(opencode.subprocess, 'run', side_effect=fake_run):
            cli.run_managed(root, instruction, args)
        self.assertEqual(len(calls), 2)
        self.assertIn('co-design requires both hardware and workload changes', calls[1][-1])
        agent = json.loads((root / 'agent.json').read_text())
        self.assertEqual(agent['status'], 'completed')
        self.assertEqual(agent['continuation_count'], 1)
        self.assertEqual(agent['continuation_stop_reason'], 'workspace_valid')
        receipt = runs.seal(root)
        self.assertTrue((root / 'submission.json').exists())
        self.assertTrue(receipt['candidate_digest'].startswith('sha256:'))
