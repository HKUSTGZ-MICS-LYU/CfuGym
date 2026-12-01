# CFU agent: Vivado FPGA PPA and fail-fast validation

## Select the FPGA backend

```bash
conda run --no-capture-output -n mico_env python agents/run_cfu_agent.py \
  --task 'your workload' --cost-backend vivado \
  --fpga-part xcau25p-ffvb676-2-e --target-frequency-mhz 100 \
  --validation-mode parallel --eda-timeout 3600 --vivado-threads 4
```

New runs default to **Artix UltraScale+ AU25P**, complete part
`xcau25p-ffvb676-2-e` (FFVB676 package, -2 speed grade, extended temperature),
at **100 MHz**. Both options may be omitted for these defaults. Vivado 2025.2's
installed device database was queried to confirm this exact part is available.
For a physical board, override the part to match its actual package/speed grade.
This default change is not a new PnR result: retain prior Artix-7 evidence under
its original device, and rerun implementation before claiming AU25P timing/power.

This is an autonomous design run, not a read-only command: it may call the model,
apply allowlisted run-workspace edits and launch the toolchain. Use `--dry-run`
for planning only. `--cost-backend yosys` remains the default/fast proxy.
`--skip-cost` skips the selected backend; legacy `--skip-yosys` is valid only with
Yosys. `--skip-sim` retains its historical generation/conformance skip behavior:
it cannot be used to obtain a fully validated FPGA design without hardware inputs.

New CLI runs use flow version 2 and parallel validation by default.
`--validation-mode serial` runs the same validation protocols without concurrency.
Old checkpoints without the new fields keep the legacy serial/Yosys graph path.
Resume reuses recorded EDA configuration; explicit conflicting overrides are
rejected. The existing conservative pending-operation recovery guard remains.

## Measured scopes

There is **one whole-SoC synthesis and implementation**, not a second standalone
CFU implementation. The fixed flow reads MiCoSocGen hardware RTL, applies the
100 MHz (10 ns) XDC before synthesis, and runs synthesis, opt, placement, physical
optimization and routing on the selected part. It preserves synthesis hierarchy
(`flatten_hierarchy none`, not `DONT_TOUCH`) so one `AgentCfu` instance can be
identified and attributed. Unexpected/missing/ambiguous CFU hierarchy is an error.

- Whole SoC: post-synthesis/post-route LUT, FF, LUTRAM, RAMB18/36, BRAM36-equivalent
  tiles and DSP; post-route setup/hold slack, negative slack and route/DRC state;
  dynamic/device-static power and confidence.
- CFU: the same resource types for the CFU hierarchy and descendants, hierarchical
  dynamic power, and internal/entering/leaving/through path timing at the SoC
  clock. These path groups overlap. No internal path is explicitly not applicable,
  not zero slack. This is **not standalone CFU Fmax**, marginal SoC cost or a
  resource delta against a no-CFU baseline.
- Power is Vivado **vectorless estimation**, not board measurement or workload
  activity-derived power. Sub-milliwatt report bounds remain bounds, not zero.
  If Vivado omits the `AgentCfu` leaf from its hierarchy power table, the summary
  records the whole-SoC dynamic total only as a conservative inclusive upper bound
  for CFU dynamic power (`whole_soc_dynamic_power_upper_bound`), never as a CFU
  point estimate. If the SoC dynamic total is also unavailable, the gate remains
  blocked. Device-static power is not apportioned to the CFU. Do not sum hierarchy
  parents and children or compare variants with different activity assumptions.
- The flow evaluates mapped/routed FPGA logic, not a board pinout or bitstream.
  Reset and UART are explicit asynchronous external timing exceptions. It does
  not mask CPU/CFU internal paths or waive all implementation DRCs. Exact UCIO-1
  violations (missing board pin LOC) are reported separately as `board_unbound`,
  retaining their raw severity/count: a part-only PPA flow is not a board-ready
  bitstream. All other critical/error DRCs remain blocking. Required
  setup/hold closure, route completeness and internal timing coverage must pass;
  a vendor exit code of zero alone is insufficient.

The existing measured simulation cycle counts and speedup remain separate from
STA; no speedup is inferred from compilation, routing or target frequency.

## Yosys Cost Wall before vendor implementation

Both `--cost-backend yosys` and `--cost-backend vivado` enforce
`--max-yosys-cells N` (positive integer; default **100000**). For example:

```bash
# Option appended to a normal design-agent invocation:
--cost-backend vivado --max-yosys-cells 100000
```

The existing standalone-CFU precheck uses generic Yosys `techmap` and `abc -fast`,
not coarse RTL operator counts. The wall compares parsed `cells`
(`summary.json`'s `metrics.num_cells`) with the inclusive run limit. Agent designs
use standalone `AgentCfu`, not CPU/SoC cells; other flows retain their selected
cost top, recorded alongside the measurement. Keep the mapping basis/top fixed
when comparing counts. Generic mapped cells are an engineering complexity proxy,
**not FPGA LUT/FF/DSP counts, a device-fit proof, or a guaranteed runtime bound**.
The initial 100000 limit is a conservative policy, not a measured Vivado ceiling.

- At or below the cap: continue normal cost evaluation, including Vivado when
  selected. The wall does not certify correctness, timing or routability.
- Above it: do not launch Vivado. Record a Host failure with category/reason
  `cost_budget_exceeded`, actual cells, limit, synthesis top and report path.
  Preserve the successful Yosys measurement separately from the failed budget
  check. Existing fail-fast validation cancels the sibling when appropriate;
  only the coordinator spends the existing repair/submission budget.
- The existing implementation repair prompt receives the failure ID, measured
  values and guidance: reduce parallel lanes/unrolling, share multipliers/ALUs,
  or compute across bounded cycles while preserving the full required semantics.
  The limit is also stated in analysis/ISA/implementation/optimization prompts
  before a large design is proposed. No extra model stage is introduced.
- Missing, negative or non-integer cell counts fail closed with
  `cost_metrics_invalid`; they are not evidence that the design is too large.
- Successful gate and command artifacts retain `cost_wall` evidence; failures
  are inspectable through the normal failure tools and `11_cost/result.yaml`.
  A passing re-evaluation clears old failure feedback.
- `--dry-run`, execution opt-outs and explicit cost skips remain uncertified;
  zero/negative limits do not disable the wall and are rejected by the CLI.

The run/checkpoint state records `max_yosys_cells`. Cost fingerprints include the
cap and policy version for both backends; changing the cap invalidates cost and
paired-validation evidence, not hardware/simulation measurements. Resume retains
its recorded cap and rejects conflicting explicit options. Legacy missing caps
use 100000 only after existing checkpoint-safety/freshness checks; pre-wall cost
fingerprints are not grandfathered. Old checkpoints with stale fingerprints may
require a fresh run. Keep vendor timeouts and worker cleanup enabled: a smaller
CFU can still encounter a tool/IPC failure, and this wall does not repair one.

## Immutable inputs and results

A successful Vivado-enabled hardware gate freezes the complete generated RTL,
headers and memory initialization files under the run's
`10_validation/rtl_snapshots/<fileset-hash>/`. A manifest binds each file hash to
the current hardware/configuration fingerprint. No simulator RTL is accepted.
The EDA worker revalidates these bytes and stages a private copy. SBT is not
invoked by the Vivado branch.

Per-evaluation results live under
`11_cost/evaluations/<evaluation_id>/vivado/`: `summary.json`, `summary.md`, raw
utilization/power/timing/DRC/route reports, Tcl constraints, launch provenance,
complete logs and synthesis/implementation checkpoints. Failed runs retain
available partial reports. The current cost gate carries the parsed PPA and
fingerprints; CLI/final report label stale evidence historical. The optimization
area axis is CFU post-route LUT, comparable only under the same backend, part,
frequency and metric; FF/BRAM/DSP are retained alongside it.

The standalone tool is `skills/cfu-designer/scripts/vivado_ppa_report.py`.
It requires an explicit complete fileset, fresh output directory and run-confined
input/output paths. It does not accept arbitrary Tcl or simulation RTL. The fixed
Tcl is `skills/cfu-designer/scripts/vivado_ppa.tcl`.

## Fail-fast semantics

After software build, `validate_candidate` coordinates two workers:

1. Simulation, including the existing result/CFU-status/performance checks.
2. EDA, including the selected backend's implementation/report/timing checks.

The first command failure or semantic failure cancels the sibling's complete
process group (TERM, bounded grace, then KILL/reap). It does not wait for normal
simulation/PnR completion. Only bounded cancellation cleanup is awaited; if
termination cannot be confirmed the harness stops rather than repairing while a
stale worker remains active. Cancelled work is not a second design failure.
One coordinator merges the two gate deltas and spends at most one repair slot.
An unexpected Python/framework bug still raises, without becoming design repair.

Each evaluation has its own ID and command logs. Startup and commit fingerprints
must match. Only the coordinator publishes state; old batches cannot certify a
new candidate. A native LangGraph task records the whole validation group, avoiding
ordinary fan-out super-step barriers and preserving a replayed race decision.
The journal and artifact manifest protect short read/merge/write operations with
per-path locks, not locks across external commands. Mid-effect crashes retain
the existing conservative refusal to replay uncertain side effects.

Simulation still elaborates a simulator-specific Scala wrapper from the same
candidate/configuration; it does not directly consume the Vivado snapshot. This
flow does not claim bit-identical simulator/PnR RTL.

## Validation

Fast tests use fakes/events and never invoke a real model, SBT or Vivado:

```bash
conda run -n mico_env python -m unittest \
  agents.tests.test_fpga_integration agents.tests.test_parallel_validation \
  agents.tests.test_vivado_ppa agents.tests.test_module_layout \
  agents.tests.test_cost_wall agents.tests.test_cost_budget_config \
  agents.tests.test_cost_budget_prompts
```

A real toolchain acceptance must be run separately in a fresh artifact directory,
with matched candidate, ISA, software ELF and generation flags. Keep exact
commands, complete logs, input hashes, branch timestamps and post-route reports.
A missing license, read-only SBT cache or failed timing is a failed/incomplete
acceptance, never a fabricated pass. Historical generated RTL can test script
compatibility, but cannot certify a new candidate or replace this acceptance.
