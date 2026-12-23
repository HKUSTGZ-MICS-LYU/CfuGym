"""Public, source-only Embench co-design tasks. Never export the grading tree."""

from dataclasses import dataclass
import math
from pathlib import Path
import re

from agents.cfu_design_agent.benchmark import embench, embench_patchers, tflm
from agents.cfu_design_agent.flow import gates
from agents.cfu_design_agent.runtime import cost_budget, source_visibility, tools, vivado

ROOT = Path(__file__).resolve().parents[1]
TASKS = (
    'aha-mont64', 'crc32', 'depthconv', 'edn', 'huffbench', 'matmult-int',
    'md5sum', 'nettle-aes', 'nettle-sha256', 'nsichneu', 'picojpeg', 'qrduino',
    'sglib-combined', 'slre', 'statemate', 'tarfind', 'ud', 'wikisort', 'xgboost',
)
TFLM_TASKS = tflm.TASKS
ALL_TASKS = TASKS + TFLM_TASKS
LANGUAGES = ('spinal', 'verilog', 'amaranth')
BACKENDS = ('yosys', 'vivado')
TEMPLATE = 'skills/cfu-designer/assets/templates/cfu_intrinsics.h'
DEFAULT_SOLVE_TIMEOUT = 3600
DEFAULT_GRADE_TIMEOUT = 1800
DEFAULT_MAX_LLM_CALLS = 500
DEFAULT_MAX_TOTAL_TOKENS = 20_000_000


def llm_budget_flags_are_default(args):
    """True when proxy budget flags were omitted or kept at documented defaults."""
    return (
        args.max_llm_calls in (0, DEFAULT_MAX_LLM_CALLS)
        and args.max_total_tokens in (0, DEFAULT_MAX_TOTAL_TOKENS)
    )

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
    'tflm': {'tasks': TFLM_TASKS, 'weights': None},
    'tflm-mini': {'tasks': tflm.MINI, 'weights': None},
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
        unknown = set(preset['tasks']) - set(ALL_TASKS)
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
        if self.name not in ALL_TASKS or self.hw_lang not in LANGUAGES or self.cost_backend not in BACKENDS:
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
        for path in embench.benchmark_headers(ROOT, self.name):
            headers[f'src/{path.name}'] = path.read_text(errors='replace')
        for folder, prefix in [(f'{embench.EMBENCH_ROOT}/support', 'support'),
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

    def instruction(self, paths, *, scratch='/tmp', self_test=None,
                    round_number=None, max_rounds=None):
        if (round_number is None) != (max_rounds is None):
            raise ValueError('round_number and max_rounds must be provided together')
        if round_number is not None:
            if (isinstance(round_number, bool) or isinstance(max_rounds, bool)
                    or not isinstance(round_number, int) or not isinstance(max_rounds, int)
                    or max_rounds < 1 or not 1 <= round_number <= max_rounds):
                raise ValueError('expected 1 <= round_number <= max_rounds')
        editable = ', '.join(sorted(paths))
        if max_rounds is not None and max_rounds > 1:
            remaining_after = max_rounds - round_number
            remaining_total = remaining_after + 1
            if remaining_after > 0:
                submission_policy = (
                    f'- A sealed submission is required for scoring. This is a multi-round '
                    f'evaluation: round {round_number} of {max_rounds} ({remaining_after} '
                    f'submission round(s) remain after this round; {remaining_total} total '
                    'including this one). Use `bench submit` to seal a clean, verified candidate '
                    'for this round to receive bounded host-judge feedback and improve PPA in '
                    'later rounds. Do not leave an unsealed candidate when the budget or timeout '
                    'is near. A normal exit also seals the current files if you did not submit '
                    'explicitly; no Git commit or report is required.\n\n'
                )
                workflow_step4 = (
                    '4. Validate this round\'s candidate with public checks and seal it with '
                    '`bench submit` before the round budget ends, leaving remaining rounds for '
                    'feedback-guided repair or further PPA optimization.'
                )
            else:
                submission_policy = (
                    f'- A sealed submission is required for scoring. This is the FINAL round of a '
                    f'multi-round evaluation: round {round_number} of {max_rounds} (0 submission '
                    'rounds remain after this round). Use `bench submit` to seal your best '
                    'verified, highest-PPA candidate before the budget or timeout ends. Do not '
                    'leave an unsealed candidate when the budget or timeout is near. A normal '
                    'exit also seals the current files if you did not submit explicitly; no Git '
                    'commit or report is required.\n\n'
                )
                workflow_step4 = (
                    '4. Consolidate and seal your best verified, highest-PPA candidate with '
                    '`bench submit` before the budget or timeout ends; avoid risky last-minute '
                    'rewrites.'
                )
        else:
            submission_policy = (
                '- A sealed submission is required for scoring. This is a single-submit '
                'evaluation: you have ONLY ONE official submission for this task. Aim for a '
                'strong PPA design (high cold single-call speedup well above the floor, low cell '
                'cost within budget, and clean timing) rather than a minimal placeholder CFU. '
                'Use `bench submit` to seal your final verified answer before the budget or '
                'timeout ends. Do not leave an unsealed candidate when the budget or timeout is '
                'near. A normal exit also seals the current files if you did not submit '
                'explicitly; no Git commit or report is required.\n\n'
            )
            workflow_step4 = (
                '4. Refine within your budget only when measurements show clear PPA headroom '
                '(keep a working backup in /scratch before major edits), then seal your best '
                'passing candidate with `bench submit` before the budget or timeout ends.'
            )
        return (
            f'# Embench {self.name} CFU optimization\n\n'
            f'Goal: design and implement a general RISC-V CFU in {self.hw_lang} and its matching C '
            f'workload for Embench {self.name}, targeting RV32IMC and the default AgentCfu parameters. '
            f'The official hidden verifier must pass, the design must stay within '
            f'{self.max_yosys_cells} generic cells on {self.cost_backend}, and the sealed submission '
            f'must achieve at least {gates.MIN_EMBENCH_SPEEDUP_X100 / 100:.2f}x cold single-call '
            f'speedup over the scalar reference at {self.target_frequency_mhz:g} MHz.\n\n'
            '## Workspace and constraints\n'
            f'- Edit only these files: {editable}. Use {scratch} for scratch files.\n'
            '- Preserve exact behavior for all legal inputs, and preserve original interfaces, '
            'input generation, timing, and verification placeholder comments (including the '
            'hidden-body comments).\n'
            '- Do not hard-code results, samples, or verification outcomes.\n'
            '- Both the hardware design and the workload source must change; do not leave either '
            'side unchanged.\n'
            '- Implement custom0 intrinsics in include/cfu_intrinsics.h and call a cfu_* datapath '
            'operation from the workload.\n'
            '- Do not modify platform, simulator, build, harness, support, or board files '
            '(including MiCoSoc*, build.sbt, sw/, /platform/repo and /opt/cfubench).\n'
            '- Use only the provided workspace, platform sources, and local toolchains. '
            'Do not access the internet or use web/search tools; Web Search and WebFetch are '
            'disabled in this evaluation environment.\n\n'
            '## Verification and submission\n'
            '- `bench check` performs a static preflight of the current files without compiling or '
            'sealing them.\n'
            '- Public `selftest` uses a public verifier stub. Official grading restores the '
            'authoritative verifier and hidden test inputs; passing public selftest is necessary '
            'but not sufficient.\n'
            + (f'- {self_test.strip()}\n' if self_test else '')
            + submission_policy +
            '## Suggested workflow (not a solution recipe)\n'
            '1. Inspect and Analyze the workload, baseline/profile, CFU interface, and editable files.\n'
            '2. Target the dominant hot loop directly and design a general, strong-PPA datapath '
            'and matching C workload.\n'
            '3. Use `bench check`, `selftest --mode sw` for fast compile/link checks, '
            '`selftest --mode unit --test /scratch/dev_tests/<name>.c [--link-workload]` for fast '
            'scalar-vs-CFU unit simulation, `selftest --mode hw [--with-yosys]` for hardware/Yosys '
            'cell estimates, and `selftest --mode full` for the public Embench smoke test; '
            'keep self-tests under /scratch/dev_tests (never submitted or used by official grading).\n'
            + workflow_step4
        )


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
