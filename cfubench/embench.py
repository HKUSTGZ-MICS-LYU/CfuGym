"""Public, source-only Embench co-design tasks. Never export the grading tree."""

from dataclasses import dataclass
import math
from pathlib import Path
import re

from agents.cfu_design_agent.benchmark import embench, embench_patchers
from agents.cfu_design_agent.flow import gates
from agents.cfu_design_agent.runtime import cost_budget, source_visibility, tools, vivado

ROOT = Path(__file__).resolve().parents[1]
TASKS = (
    'aha-mont64', 'crc32', 'depthconv', 'edn', 'huffbench', 'matmult-int',
    'md5sum', 'nettle-aes', 'nettle-sha256', 'nsichneu', 'picojpeg', 'qrduino',
    'sglib-combined', 'slre', 'statemate', 'tarfind', 'ud', 'wikisort', 'xgboost',
)
LANGUAGES = ('spinal', 'verilog', 'amaranth')
BACKENDS = ('yosys', 'vivado')
TEMPLATE = 'skills/cfu-designer/assets/templates/cfu_intrinsics.h'

# Mini-5 is the benchmark subset defined in the original CfuGym repository
# (docs/embench_presets.md and agents/experiments/harness/presets.py).  The
# weights are historical stratum sizes used for weighted MiniScore reporting;
# they are not repeat counts.  The cfubench pilot only exposes the selection
# and weights here; aggregate scoring remains outside the per-task CLI.
MINI_WEIGHTS = {
    'nettle-sha256': 4,
    'tarfind': 5,
    'wikisort': 3,
    'xgboost': 5,
    'picojpeg': 2,
}
MINI_TASKS = tuple(MINI_WEIGHTS)
PRESETS = {
    'full': {'tasks': TASKS, 'weights': None},
    'mini': {'tasks': MINI_TASKS, 'weights': MINI_WEIGHTS},
}


def preset_tasks(name):
    try:
        return tuple(PRESETS[name]['tasks'])
    except KeyError as exc:
        raise ValueError(f'unknown benchmark preset: {name}') from exc


def preset_weights(name):
    preset_tasks(name)
    weights = PRESETS[name]['weights']
    return dict(weights) if weights is not None else None


def check_suite():
    found = set(embench.list_benchmarks(ROOT))
    if found != set(TASKS):
        raise ValueError(f'Embench suite mismatch: {sorted(found ^ set(TASKS))}; check the pinned submodule')
    for name, preset in PRESETS.items():
        unknown = set(preset['tasks']) - set(TASKS)
        if unknown:
            raise ValueError(f'preset {name} references unknown tasks: {sorted(unknown)}')


@dataclass(frozen=True)
class Task:
    name: str
    hw_lang: str
    cost_backend: str
    fpga_part: str = vivado.DEFAULT_PART
    target_frequency_mhz: float = vivado.DEFAULT_FREQUENCY_MHZ
    max_yosys_cells: int = cost_budget.DEFAULT_MAX_CELLS
    eda_timeout: int = 3600
    vivado_threads: int = 4

    def __post_init__(self):
        if self.name not in TASKS or self.hw_lang not in LANGUAGES or self.cost_backend not in BACKENDS:
            raise ValueError('unknown Embench task, language or cost backend')
        if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]*', self.fpga_part):
            raise ValueError('invalid FPGA part name')
        if not math.isfinite(self.target_frequency_mhz) or not 0 < self.target_frequency_mhz <= 1000:
            raise ValueError('target frequency must be in (0, 1000] MHz')
        if self.eda_timeout < 1 or not 1 <= self.vivado_threads <= 16:
            raise ValueError('invalid EDA timeout or Vivado thread count')
        cost_budget.max_cells({'max_yosys_cells': self.max_yosys_cells})

    def sources(self):
        check_suite()
        files = embench.benchmark_source_files(ROOT, self.name)
        raw = {Path(f).name: (ROOT / f).read_text(errors='replace') for f in files}
        if not any(embench.has_real_verification(text) for text in raw.values()):
            raise ValueError('no verifiable reference')
        patched = embench_patchers.apply_benchmark_patches(self.name, raw)
        private = {f'src/{k}': v for k, v in patched.sources.items()}
        # huffbench moves its oracle to a private driver; export only its public header.
        headers = {f'support/{k}': v for k, v in patched.support_files.items() if k.endswith('.h')}
        for folder, prefix in [(embench.benchmark_dir(self.name, ROOT), 'src'),
                               (f'{embench.EMBENCH_ROOT}/support', 'support'),
                               (embench.BOARD_ROOT, 'board')]:
            for path in sorted((ROOT / folder).glob('*.h')):
                headers[f'{prefix}/{path.name}'] = path.read_text(errors='replace')
        library = {'spinal': f'{tools.DESIGN_SCAFFOLD_ROOT}/AgentCfuLib.scala',
                   'amaranth': 'src/main/python/amaranth_cfu/AgentCfuAmaranthLib.py'}
        if self.hw_lang in library:
            path = ROOT / library[self.hw_lang]
            headers[f'design/{path.name}'] = path.read_text()
        for source in tools.design_source_files(self.hw_lang):
            private[f'design/{Path(source).name}'] = (ROOT / source).read_text()
        private['include/cfu_intrinsics.h'] = (ROOT / TEMPLATE).read_text()
        return private, headers

    def instruction(self, paths, *, scratch='/tmp', self_test=None):
        return (f'Accelerate Embench {self.name} with a {self.hw_lang} RISC-V CFU and its C kernel. '
                'Preserve exact behavior for all legal inputs. Implement custom0 intrinsics in '
                'include/cfu_intrinsics.h and call a cfu_* datapath operation from the workload. '
                'Target RV32IMC, default AgentCfu parameters. Preserve interfaces, input generation, '
                'timing and verification, including the hidden-body comments. Do not hard-code results. '
                f'The cold single-call speedup target is {gates.MIN_EMBENCH_SPEEDUP_X100 / 100:.2f}x; '
                f'the cost backend is {self.cost_backend}, with a {self.max_yosys_cells} generic-cell limit. '
                f'Target frequency: {self.target_frequency_mhz:g} MHz. Edit only these files: '
                + ', '.join(sorted(paths)) + f'. Use {scratch} for scratch files. '
                'Do not modify platform, simulator, build or harness files '
                '(including MiCoSoc*, build.sbt, sw/, /platform/repo and /opt/cfubench). '
                + (self_test + ' ' if self_test else '') +
                '`bench check` performs a static preflight of the current files without compiling or sealing them; '
                '`bench submit` seals your final answer, after which you should exit. '
                'A normal exit also seals the current files if you did not submit explicitly; no Git commit or report is required.')


def public_view(files):
    return {k: source_visibility.mask_verifier_bodies(v) if k.endswith(('.c', '.h')) else v
            for k, v in files.items()}


def restore_source(original, edited):
    """Only restore host bytes inside the original verifier placeholder(s)."""
    before = source_visibility.verifier_body_ranges(original)
    after = source_visibility.verifier_body_ranges(edited)
    if len(before) != len(after) or edited.count(source_visibility.MARKER) != len(before):
        raise ValueError('verifier placeholder missing or duplicated')
    for (a, b), (i, j) in reversed(list(zip(before, after))):
        if edited[i:j].strip() != source_visibility.MARKER:
            raise ValueError('verifier body changed')
        edited = edited[:i] + original[a:b] + edited[j:]
    return edited
