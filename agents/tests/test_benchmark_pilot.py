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
            'Use /scratch for scratch files',
            'public verifier stub',
        ):
            self.assertIn(phrase, text)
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
