"""Offline simulation concurrency contracts. No sbt, Verilator, or API calls."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agents.cfu_design_agent.runtime import dependencies, isolated_sim as sim, observations, resource_slots, sbt_guard, tools
from agents.cfu_design_agent import cli as agent_cli
from agents.experiments.harness import experiment


class IsolatedSimTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = 'agents/generated/runs/abc'
        self.dir = self.root / self.run
        self.dir.mkdir(parents=True)
        self.elf = self.dir / 'program.elf'
        self.elf.write_bytes(b'initial')
        self.main = Path(sim.MAIN.replace('.', '/') + '.class')
        self.classes = self.root / 'classes'
        (self.classes / self.main).parent.mkdir(parents=True)
        (self.classes / self.main).write_bytes(b'old')
        self.jar = self.root / 'deps.jar'
        self.jar.write_bytes(b'jar')
        self.argv = ['sbt', 'set overlay', sim.PREFIX + '--load-elf ' + self.run + '/program.elf --with-rvc']
        self.box = tools.RepoToolbox(self.root, run_root=self.run,
                                     policy=SimpleNamespace(check_command=lambda *args: None))
        env = patch.dict(os.environ, CFU_ISOLATED_SIM='1', CFU_SIM_SLOTS='2', CFU_SIM_WALL_SECONDS='10')
        env.start()
        self.addCleanup(env.stop)

    def compile(self, args):
        self.assertEqual(args, self.argv[:-1] + ['export Runtime / fullClasspath'])
        with self.assertRaises(subprocess.TimeoutExpired):
            with sbt_guard.command_guard(['sbt'], self.root, 0):
                self.fail('build not locked')
        return subprocess.CompletedProcess(args, 0, f'[info] building\n{self.classes}:{self.jar}\n', '')

    def test_two_jvms_with_independent_snapshots_release_build_lock(self):
        barrier = threading.Barrier(2, timeout=5)
        paths = set()
        def invoke(args, **kw):
            if args[0] == 'sbt':
                return self.compile(args)
            self.assertEqual(args[0], 'java')
            self.assertEqual(kw['timeout'], 10)
            self.assertEqual(kw['env']['SPINALSIM_WORKSPACE'], str(kw['cwd'] / 'simWorkspace'))
            paths.add(kw['cwd'])
            barrier.wait()
            with sbt_guard.command_guard(['sbt'], self.root, 2):
                (self.classes / self.main).write_bytes(b'new')
                self.elf.write_bytes(b'new')
            cp = args[args.index('-cp') + 1].split(':')
            self.assertEqual((Path(cp[0]) / self.main).read_bytes(), b'old')
            self.assertEqual(Path(args[args.index('--load-elf') + 1]).read_bytes(), b'initial')
            self.assertTrue(all(Path(v).parent == kw['cwd'] for v in cp))
            return subprocess.CompletedProcess(args, 0, 'done', '')
        with patch.object(sim.processes, 'run', side_effect=invoke), ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(self.box.run_command, self.argv, command_id='soc_sim') for _ in range(2)]
            results = [f.result(timeout=8) for f in futures]
        self.assertEqual(len(paths), 2)
        self.assertFalse(any(p.exists() for p in paths))
        self.assertEqual({r['sbt_timing']['slot'] for r in results}, {0, 1})
        for r in results:
            self.assertEqual(r['stdout_tail'], 'done')
            self.assertTrue({'slot_wait_seconds', 'workspace_wait_seconds', 'sbt_seconds',
                             'snapshot_seconds', 'sim_jvm_seconds'} <= r['sbt_timing'].keys())

    def test_watchdog_reaps_fake_simulator_and_releases_slot(self):
        # Exercise the real cancellation-aware process runner with tiny stand-ins.
        for name, body in [('sbt', f'echo "{self.classes}:{self.jar}"'), ('java', 'exec sleep 30')]:
            script = self.root / name
            script.write_text('#!/bin/sh\n' + body + '\n')
            script.chmod(0o700)
        with patch.dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}", CFU_SIM_SLOTS='1', CFU_SIM_WALL_SECONDS='1'):
            with self.assertRaises(subprocess.TimeoutExpired) as err:
                self.box.run_command(self.argv, command_id='soc_sim', timeout=5)
        self.assertEqual(err.exception.phase, 'sim_jvm')
        self.assertEqual(err.exception.timeout, 1)
        self.assertIn('sim_jvm_seconds', err.exception.sbt_timing)
        self.assertFalse(list(self.dir.glob('sim-*')))
        with resource_slots.acquire(self.root, 'sim', 0, 1, {}):
            with self.assertRaises(subprocess.TimeoutExpired) as queue:
                with resource_slots.acquire(self.root, 'sim', 0, 1, {}):
                    self.fail('over capacity')
        self.assertEqual(queue.exception.phase, 'slot_wait')
        for phase in ('slot_wait', 'workspace_wait'):
            self.assertEqual(observations.classify_failure('sim', {'timed_out': True, 'timeout_phase': phase}, ''), 'environment')

    def test_foreign_input_and_bad_classpath_fail_closed(self):
        (self.root / 'foreign.elf').write_bytes(b'n/a')
        with patch.object(sim.processes, 'run') as runner:
            with self.assertRaises(OSError):
                self.box.run_command(['sbt', sim.PREFIX + '--load-elf foreign.elf'], command_id='soc_sim')
            runner.assert_not_called()
            runner.return_value = subprocess.CompletedProcess([], 0, '[info] no classpath', '')
            with self.assertRaises(OSError):
                self.box.run_command(self.argv, command_id='soc_sim')
            runner.assert_called_once()

    def test_fingerprint_isolated_only_and_legacy_queue_category(self):
        state = {'workdir': str(self.root), 'run_root': self.run, 'flow_version': 2}
        isolated = dependencies.input_fingerprints(state)
        with patch.dict(os.environ, CFU_ISOLATED_SIM='0'):
            legacy = dependencies.input_fingerprints(state)
            with sbt_guard.command_guard(['sbt'], self.root, 1):
                with self.assertRaises(subprocess.TimeoutExpired) as err:
                    with sbt_guard.command_guard(['sbt'], self.root, 0):
                        self.fail('expected contention')
            self.assertFalse(hasattr(err.exception, 'phase'))
        for k in ('sim', 'hw_conformance', 'validation_pair'):
            self.assertNotEqual(isolated[k], legacy[k])
        self.assertEqual(isolated['hw_build'], legacy['hw_build'])

    def test_default_and_policy_boundaries(self):
        with patch.dict(os.environ, CFU_ISOLATED_SIM='0'), patch.object(tools.subprocess, 'run',
                return_value=subprocess.CompletedProcess([], 0, '', '')) as runner:
            self.box.run_command(self.argv, command_id='soc_sim')
            self.assertEqual(runner.call_args.args[0], self.argv)
        with patch.object(sim, 'run') as runner:
            self.box.run_command(self.argv, command_id='soc_sim', execute=False)
            with patch.object(self.box.policy, 'check_command', side_effect=tools.PolicyError('denied')):
                with self.assertRaises(tools.PolicyError):
                    self.box.run_command(self.argv, command_id='soc_sim')
        runner.assert_not_called()

    def test_vivado_has_its_own_slots_and_releases_after_failure(self):
        argv = ['python3', 'vivado_ppa_report.py']
        with patch.dict(os.environ, CFU_VIVADO_SLOTS='1'), \
             patch.object(tools.subprocess, 'run', return_value=subprocess.CompletedProcess(argv, 0, '', '')) as runner:
            with resource_slots.acquire(self.root, 'vivado', 0, 1, {}):
                with self.assertRaises(subprocess.TimeoutExpired) as err:
                    self.box.run_command(argv, command_id='vivado_cost', timeout=0)
                self.assertEqual(err.exception.phase, 'vivado_slot_wait')
                self.assertEqual(observations.classify_failure('cost', {'timeout_phase': err.exception.phase}, ''), 'environment')
                runner.assert_not_called()
                with resource_slots.acquire(self.root, 'sim', 0, 1, {}), sbt_guard.command_guard(['sbt'], self.root, 0):
                    result = self.box.run_command(['yosys'], command_id='yosys_cost')
                    self.assertNotIn('vivado_timing', result)
                with patch.dict(os.environ, CFU_VIVADO_SLOTS='2'):
                    result = self.box.run_command(argv, command_id='vivado_cost', timeout=0)
                    self.assertEqual(result['vivado_timing']['slot'], 1)
            runner.side_effect = OSError('worker startup failed')
            with self.assertRaises(OSError):
                self.box.run_command(argv, command_id='vivado_cost', timeout=0)
            runner.side_effect = None
            result = self.box.run_command(argv, command_id='vivado_cost', timeout=0)
            self.assertEqual(result['vivado_timing']['slot'], 0)
            self.assertIn('vivado_seconds', result['vivado_timing'])

    def test_resume_does_not_mix_sim_protocols(self):
        experiment.check_sim_resume({})
        prior = {'sim_protocol': sim.protocol()}
        experiment.check_sim_resume(prior)
        with self.assertRaises(SystemExit):
            experiment.check_sim_resume({'exp_id': 'old'})
        with patch.dict(os.environ, CFU_SIM_SLOTS='3'):
            with self.assertRaises(SystemExit):
                experiment.check_sim_resume(prior)
        with patch.dict(os.environ, CFU_VIVADO_SLOTS='0'):
            with self.assertRaises(OSError):
                resource_slots.vivado_slots()

    def test_legacy_cli_explicit_isolated_simulation_controls(self):
        def args(extra):
            return agent_cli.build_parser().parse_args(["--task", "x", *extra])

        with patch.dict(os.environ, {}, clear=True):
            with agent_cli._execution_environment(args([])):
                self.assertEqual(os.environ["CFU_ISOLATED_SIM"], "1")
            self.assertNotIn("CFU_ISOLATED_SIM", os.environ)
            with agent_cli._execution_environment(args(["--no-isolated-sim"])):
                self.assertEqual(os.environ["CFU_ISOLATED_SIM"], "0")
            with agent_cli._execution_environment(args([
                    "--sim-slots", "3", "--sim-wall-seconds", "90", "--vivado-slots", "2"])):
                self.assertEqual((os.environ["CFU_ISOLATED_SIM"], os.environ["CFU_SIM_SLOTS"],
                                  os.environ["CFU_SIM_WALL_SECONDS"], os.environ["CFU_VIVADO_SLOTS"]),
                                 ("1", "3", "90", "2"))
            with self.assertRaises(SystemExit):
                with agent_cli._execution_environment(args(["--no-isolated-sim", "--sim-slots", "2"])):
                    pass
        with patch.dict(os.environ, {"CFU_ISOLATED_SIM": "0"}):
            with agent_cli._execution_environment(args([])):
                self.assertEqual(os.environ["CFU_ISOLATED_SIM"], "0")
            with agent_cli._execution_environment(args(["--isolated-sim"])):
                self.assertEqual(os.environ["CFU_ISOLATED_SIM"], "1")
