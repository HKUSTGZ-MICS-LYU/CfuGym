"""Native reference smoke tests; never used to grade candidate code."""

import hashlib
from pathlib import Path
import subprocess
import tempfile

from agents.cfu_design_agent.benchmark import tflm


ROOT = Path(__file__).resolve().parents[1]


def _execute(*args):
    try:
        return subprocess.run(args, stdout=subprocess.PIPE, check=True, timeout=120).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f'{args[0]} failed: {exc}') from exc


def _source(name):
    rel = f'benchmarks/{name}'
    path = ROOT / rel
    if not (path / '.git').exists():
        raise ValueError(f'run git submodule update --init -- {rel}')
    # Use the index so a newly staged gitlink can be tested before commit.
    pin = _execute('git', '-C', ROOT, 'rev-parse', f':{rel}').decode().strip()
    head = _execute('git', '-C', path, 'rev-parse', 'HEAD').decode().strip()
    if pin != head or _execute('git', '-C', path, 'status', '--porcelain'):
        raise ValueError(f'{rel} must be clean at {pin}')
    return path, pin


def _tflm(tmp):
    src, pin = _source('tflite-micro')
    exe = tmp / 'tflm'
    adapter = ROOT / 'benchmarks/adapters/tflm'
    # Some upstream translation units (e.g. SVDF) also define interpreter
    # preparation functions. Discard unused sections rather than link TFLM.
    compiler = ('c++', '-O2', '-std=c++17', '-DTFLITE_SINGLE_ROUNDING=1',
                '-ffunction-sections', '-fdata-sections', '-Wl,--gc-sections',
                '-I', src, '-I', ROOT / tflm.COMMON)
    common = src / 'tensorflow/lite/micro/kernels/internal/common.cc'
    _execute(*compiler, adapter / 'reference.cc', common, '-o', exe)
    expected = {
        'tflm-fc-int8': [2, 4, -128, 5, 0, 127],
        'tflm-dwconv3x3-int8': [-4, -2, 5, -9, -3, 11, -10, -2, 11],
    }
    for task, values in expected.items():
        actual = list(map(int, _execute(exe, task).split()))
        if actual != values:
            raise ValueError(f'{task}: expected {values}, got {actual}')
    for task in tflm.TASKS:
        if task == 'tflm-fc-int8':  # reference.cc already checked its actual corpus
            continue
        check = adapter / 'checks' / f'{task}.cc'
        _execute(*compiler, check, common, '-o', tmp / task)
        _execute(tmp / task)
    return {'revision': pin, 'passed': list(tflm.TASKS)}


def _pqclean(tmp):
    src, pin = _source('PQClean')
    clean = src / 'crypto_kem/ml-kem-768/clean'
    common = src / 'common'
    exe = tmp / 'nistkat'
    _execute('cc', '-O2', '-std=c99', '-I', clean, '-I', common,
             '-DPQCLEAN_NAMESPACE=PQCLEAN_MLKEM768_CLEAN', *sorted(clean.glob('*.c')),
             common / 'aes.c', common / 'fips202.c', src / 'test/common/nistkatrng.c',
             src / 'test/crypto_kem/nistkat.c', '-o', exe)
    # The transcript includes deterministic test keys. Do not persist or print it.
    digest = hashlib.sha256(_execute(exe)).hexdigest()
    meta = (clean.parent / 'META.yml').read_text(encoding='utf-8')
    if f'nistkat-sha256: {digest}' not in meta.splitlines():
        raise ValueError('ML-KEM-768 KAT transcript mismatch')
    return {'revision': pin, 'passed': ['pqclean-mlkem768-kat'], 'sha256': digest}


def run(suite):
    checks = {'tflm': _tflm, 'pqclean': _pqclean}
    selected = checks if suite == 'all' else {suite: checks[suite]}
    with tempfile.TemporaryDirectory(prefix='cfubench-host-') as tmp:
        results = {name: check(Path(tmp)) for name, check in selected.items()}
    return {'status': 'passed', 'scope': 'host-reference', 'suites': results}
