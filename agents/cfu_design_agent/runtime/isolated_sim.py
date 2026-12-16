"""Opt-in execution of policy-checked MiCoSocSim commands outside the sbt lock."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile

from . import processes, resource_slots, sbt_guard

MAIN = 'vexiiriscv.soc.mico.MiCoSocSim'
PREFIX = 'runMain ' + MAIN + ' '


def protocol():
    if os.getenv('CFU_ISOLATED_SIM') != '1':
        return None
    try:
        slots = int(os.getenv('CFU_SIM_SLOTS', '2'))
        watchdog = int(os.getenv('CFU_SIM_WALL_SECONDS', '900'))
    except ValueError as exc:
        raise OSError('invalid isolated simulator settings') from exc
    if not 1 <= slots <= 16 or watchdog < 1:
        raise OSError('expected 1..16 simulation slots and a positive wall limit')
    return {'version': 'isolated-jvm-v1', 'slots': slots, 'watchdog': watchdog}


def enabled(command_id, args, run_root):
    return (command_id == 'soc_sim' and run_root and sbt_guard.is_sbt(args)
            and args[-1].startswith(PREFIX) and os.getenv('CFU_ISOLATED_SIM') == '1')


def _snapshot_classpath(output, dest):
    # sbt export prints one bare path list. Never parse an [info] command or
    # execute shell text from compiler diagnostics. Freeze every class directory.
    lines = [s.strip() for s in output.splitlines() if s.startswith('/') and os.pathsep in s]
    if len(lines) != 1:
        raise OSError('expected one exported sbt Runtime/fullClasspath')
    entries = []
    for i, raw in enumerate(lines[0].split(os.pathsep)):
        src = Path(raw)
        if not src.is_absolute():
            raise OSError('relative entry in sbt classpath')
        if src.is_dir():
            if src.name not in {'classes', 'test-classes'} or dest.is_relative_to(src.resolve()):
                raise OSError('unexpected sbt class directory')
            target = dest / f'classes-{i}'
            shutil.copytree(src, target)
        elif src.is_file() and src.suffix == '.jar':
            target = dest / f'lib-{i}.jar'
            shutil.copyfile(src, target)
        else:
            raise OSError('missing or unsupported sbt classpath entry')
        entries.append(str(target))
    if not any((Path(path) / (MAIN.replace('.', '/') + '.class')).is_file() for path in entries):
        raise OSError('MiCoSocSim not found in compiled classes')
    return os.pathsep.join(entries)


def _snapshot_inputs(args, root, run, dest):
    flags = args[-1][len(PREFIX):].split()
    if flags.count('--load-elf') != 1:
        raise OSError('isolated simulation requires one run-local ELF')
    for flag, filename in (('--load-elf', 'program.elf'), ('--agent-cfu-verilog', 'AgentCfu.v')):
        if flag not in flags:
            continue
        index = flags.index(flag) + 1
        if flags.count(flag) != 1 or index >= len(flags):
            raise OSError('ambiguous simulator input')
        source = (root / flags[index]).resolve(strict=True)
        if not source.is_relative_to(run) or not source.is_file():
            raise OSError('simulator input outside run')
        shutil.copyfile(source, dest / filename)
        flags[index] = str(dest / filename)
    return flags


def run(args, root, run_root, timeout, timing):
    root = root.resolve()
    run_dir = (root / run_root).resolve(strict=True)
    if not run_dir.is_relative_to(root) or run_dir == root:
        raise OSError('invalid isolated simulator run directory')
    config = protocol()
    if not config:
        raise OSError('isolated simulation is not enabled')
    slots, watchdog = config['slots'], config['watchdog']
    with resource_slots.acquire(root, 'sim', timeout, slots, timing), tempfile.TemporaryDirectory(dir=run_dir, prefix='sim-') as tmp:
        dest = Path(tmp)
        flags = _snapshot_inputs(args, root, run_dir, dest)
        build = [*args[:-1], 'export Runtime / fullClasspath']
        with sbt_guard.command_guard(build, root, timeout, timing=timing) as env:
            with sbt_guard.phase(timing, 'compile'):
                compiled = processes.run(build, cwd=root, input='', timeout=timeout, env=env)
            if compiled.returncode:
                return compiled
            with sbt_guard.phase(timing, 'snapshot'):
                cp = _snapshot_classpath(compiled.stdout, dest)
        # Both command_guard and the harness flock have now released. No shared
        # mutable classes, ELF, simWorkspace, Verilator output or JVM temp files.
        processes.check_cancelled()
        env['SPINALSIM_WORKSPACE'] = str(dest / 'simWorkspace')
        java = ['java', '-Xss16M', f'-Djava.io.tmpdir={dest}', '-cp', cp, MAIN, *flags]
        with sbt_guard.phase(timing, 'sim_jvm'):
            return processes.run(java, cwd=dest, input='', env=env, timeout=min(timeout, watchdog))
