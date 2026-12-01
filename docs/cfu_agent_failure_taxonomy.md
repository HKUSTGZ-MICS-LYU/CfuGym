# CFU agent failure taxonomy and evidence baseline

Recorded from run `20260928-200429-873265-70db5b1b` (embench `md5sum`, model
`gpt-5.6-terra`) and the follow-up characterization experiments of 2026-09-29.
This is the baseline for harness metrics (repair-rate, misattribution rate,
budget waste) and the reference case for the failure-evidence machinery in
`runtime/observations.py`.

## 1. Failure categories (deterministic classification)

`classify_failure` assigns each failed command exactly one category. The
category decides whether a design repair can possibly help:

| category | evidence | design-actionable | typical routing |
| --- | --- | --- | --- |
| `fail_symbol` | MiCoSocSim reported the CPU reached the fail symbol | yes | implement_hw / implement_sw |
| `case_mismatch` | conformance verdict present with failed cases | yes | implement_hw |
| `assertion` | `FAILURE <msg>` / `HDL assertion failure` in the log | yes (names the contract) | implement_hw |
| `timeout` | command timed out | yes (possible design hang) | implement |
| `liveness_timeout` | CPU has not committed for too long / commit-progress watchdog | yes (long operation or deadlock; inspect latency and test size) | implement |
| `compile` / `elaboration` / `synthesis` | toolchain diagnostics | yes | implement_hw / implement_sw |
| `sim_harness_crash` | JVM exception whose frames are in `vexiiriscv.test.*` / `spinal.sim.*`, no assertion or commit-watchdog message | **no** | stop, no repair budget spent |
| `environment` / `policy` | launcher/policy failures | no | stop or config fix |

`HARNESS_FAILURE_CATEGORIES` and `failure_is_design_actionable()` in
`observations.py` are the single source of truth; `graph.conformance_repair_target`
returns `None` for them, which stops the ladder with
"not attributable to the design" instead of routing an unfixable failure to
`implement_hw`.

`FailureObservation.source_locations` drops runtime stack frames
(`TraversableLike.scala`, `ArrayOps.scala`, ...) and never emits partial-token
matches such as `scala.c` from `scala.collection`.

### Host preconditions, execution guards and report provenance

An executed failed `profile` gate is `profile_precondition` /
`precondition_failure`: it goes directly to review, without model analysis/contract
calls or design-repair budget. Missing positive reference benchmark cycles and
explicit baseline verify failures are precondition failures too; planning/skips
remain advisory.

`instruction_encoding` reports compiled custom0 tuple or stale product/contract
binding failures. Hardware preflight uses `hardware_integrity`, with encoding
coverage explicitly checked/mismatch/unchecked. `cfu_execution_error` rejects
nonzero sticky CSR `0x801` status even when scalar result zero matches the oracle;
`cfu_status_missing` is a missing Host diagnostic, not a design repair target.
None of these bounded guards establishes full algorithmic equivalence.

`StageDeliveryFailure` preserves delivery_missing/delivery_rejected reason,
transaction audit and rollback. Unified implementation converts it to failed gates
through the existing budget; unknown exceptions preserve original type and traceback,
with CLI partial reports from native saved state or the last node-entry snapshot.

Reports distinguish `current_performance` from `last_observed_valid_performance`.
Only a passed measurement bound to current source/configuration fingerprint,
candidate/ISA hashes, repair epoch and known ELF/ASM/RTL hashes may certify current
performance. Archived observations retain their own version/snapshot hash, not a
final-candidate claim. Cost collection recovers request-ID usage from audit events;
unknown failed-request usage remains missing with known lower bounds, not zero.
Classification uses the terminal typed failure: historical HDL errors do not turn
a later probe bookkeeping crash into design failure, and commit-watchdog liveness
is not automatically treated as an infrastructure timeout.

## 2. Failure ID freshness

`failure_index()` marks each observation `current`, `resolved` (a later
success of the same rung resolves it), `stale` (an upstream rewind), or
`superseded` (an accepted implementation candidate started a newer evidence
epoch). Repair prompts list only current IDs as "valid IDs"; resolved, stale and
superseded IDs are shown as context with an explicit "do NOT re-apply a fix"
note, `inspect_failure` prints the status, and `submit_repair_diagnosis` rejects
non-current IDs. The epoch boundary matters: a rejected delivery or an earlier
draft's gap must not remain a live repair target after a new candidate has been
accepted, and an unrun check belongs under `unverified`, not under
`unimplemented`.

Case study: in the reference run the compile failure `fail_hw_build_91b6...`
was fixed by repair attempt 2, but it stayed in the "valid IDs" of attempts
3-5; all three anchored their diagnosis on the already-fixed error and re-sent
the same stale SEARCH block (`round(3 downto 0).asUInt`), which no longer
existed in the file. Two of them were rejected outright and the third applied a
semantically empty re-fix — the entire repair budget went to a resolved failure.

## 3. Approach-level loop detection

Each implementation attempt records `search_key` (the first content line of
every SEARCH block). A delivery whose key matches an already-rejected attempt
is rejected before application ("REPEATED APPROACH"), and the repair prompt
carries a `REPEATED APPROACH DETECTED` directive when the last failed attempt
repeats an earlier key — byte-level `REPEATED IDENTICAL ATTEMPT` detection
cannot see a rephrased repeat of one approach.

## 4. Delivery rejections do not spend `--max-iters`

A deterministically rejected delivery (SEARCH not found, missing deliverable,
omitted REPAIR_DIAGNOSIS) gets one corrective retry via
`_delivery_retry_transition` without consuming the design-repair budget. A
design that was delivered but fails its build is a real repair and still draws
from `--max-iters`.

## 5. Platform bug: `--agent-cfu-no-store` (load-only CfuLsu) broke simulation

**Status: FIXED (2026-09-29) in `AgentCfuFiber.getM2sParameters`.**

Characterization matrix (2026-09-29, all runs from the repo root, same
`cfu_conformance.elf` / `embench_main.elf`, `MiCoSocSim --with-rvc --with-rvm
--with-rdtime`):

| # | design overlay | ELF | flags | result |
| --- | --- | --- | --- | --- |
| a | tracked scaffold | `cfu_conformance.elf` | `--mico-agent-cfu --agent-cfu-vlen 256 --agent-cfu-bus-width 32 --agent-cfu-reg-depth 2 --agent-cfu-no-store` | crash @time=10000: `FAILURE config/load: defer requires a tick handler`, `Stream payload/valid persistence failed`, then `SimFailure: HDL assertion failure`; 0 verdicts |
| b | run MD5 design | `cfu_conformance.elf` | same explicit flags | crash @time=10000: `ArrayIndexOutOfBoundsException: Index -1 ...` at `VexiiRiscvProbe.checkCommits` (VexiiRiscvProbe.scala:595); 0 verdicts |
| c | run MD5 design | reference ELF (never calls CFU) | same explicit flags | same probe crash @time=10000 |
| d | tracked scaffold | reference ELF | same explicit flags | same HDL-assertion crash as (a) |
| e | run MD5 design | reference ELF | `--mico-agent-cfu` only (defaults) | **pass**, `EMBENCH_VERIFY_PASS`, 42 s |
| f | run MD5 design | reference ELF | `--mico-agent-cfu --agent-cfu-no-store` | probe crash @time=10000 |
| g | run MD5 design | reference ELF | `--mico-agent-cfu --agent-cfu-vlen 256 --agent-cfu-bus-width 32 --agent-cfu-reg-depth 2` (no `no-store`) | **pass** |
| h | run MD5 design | reference ELF | `--mico-agent-cfu --agent-cfu-no-load` (store-only) | **pass** |
| i | run MD5 design | reference ELF | `--agent-cfu-no-load --agent-cfu-no-store --agent-cfu-no-tilelink` | **pass** |

Conclusions:

- Defaults in `MiCoSocParam` are `vlen=256, bus-width=32, reg-depth=2`, so the
  only behavioral difference in the failing commands is `--agent-cfu-no-store`
  (`AgentCfuParameter.withStore = false`).
- The **load-enabled + store-disabled** configuration breaks the SoC simulation
  at ~time=10000 regardless of design and even when the CFU is never exercised
  (c, d, f). Store-only (h) and memory-less (i) configurations pass.
- The failure manifests as a probe bookkeeping crash (`uop.fetchId == -1` at
  commit retire) with the MD5 overlay and as HDL assertion failures with the
  scaffold; both die with zero case verdicts. The scaffold's
  `Stream payload/valid persistence failed` assertions echo the known
  width-adapter issue documented at `MiCoSoc.scala` ("Compute the actual
  CPU-side data width ... avoiding unnecessary TileLink width adapters that can
  trigger 'Stream valid persistence failed' assertions"), so the likely defect
  is the get-only TileLink master path (`putFull = SizeRange.none` in
  `AgentCfuFiber.getM2sParameters`) or its `CfuLsu` load-only FSM wiring.
- Run `20260928-200429-873265-70db5b1b` failed for exactly this reason: its ISA
  contract declared `memory.store: false`, the (deliberate, tested) flag
  forwarding added `--agent-cfu-no-store`, and the conformance ladder then died
  without a verdict. The old harness misreported this as "the CPU reached the
  fail symbol" and burned all four `implement_hw` repairs plus both
  `check_conformance` oracle repairs on it.

Follow-up (not yet done): fix the `withStore=false` platform path
(`AgentCfuFiber` / `CfuLsu` / fabric wiring), then re-run the conformance
ladder; optionally harden `VexiiRiscvProbe.checkCommits` to raise a readable
`simFailure` when a retiring uop has no fetch context instead of a raw
`ArrayIndexOutOfBoundsException`.

### 5.1 Root cause and fix (2026-09-29)

Elaboration diffing (MiCoSocGen with/without `--agent-cfu-no-store`) showed the
only structural change on the failing path: the TileLink A-channel payload
fields (`data`/`mask`/`corrupt`) vanish for a get-only master, while the fabric
keeps the aggregate fields on its internal arbiters and ties this input to `x`
literals (`.io_inputs_2_payload_mask (4'bxxxx)`). With that asymmetry present
the simulation corrupts the CPU-side streams (`LsuCacheless`/`FetchCacheless`
"Stream ... persistence failed" assertions, `AgentCfuLib` `active` assertions,
probe `fetchId == -1` crashes) even with zero CFU traffic.

Fix: `AgentCfuFiber.getM2sParameters` now declares both `get` and `putFull`
whenever the TileLink bus exists, so the A-channel layout is
configuration-independent. Over-declaring an unused transfer is safe (the
master never emits that opcode); `withLoad`/`withStore` still gate the `CfuLsu`
FSM states and the instruction table, so a disabled store builds no store
logic. `VexiiRiscvProbe.checkCommits` also reports a readable `simFailure` (with
uop/fetch/decode context) instead of a bare `ArrayIndexOutOfBoundsException`
should the bookkeeping ever desynchronize again.

Post-fix validation (same matrix):

| case | before | after |
| --- | --- | --- |
| (d) scaffold + reference ELF + explicit flags incl. `--agent-cfu-no-store` | crash @time=10000 (assertions) | **pass**, `EMBENCH_VERIFY_PASS` |
| (f) MD5 design + reference ELF + `--agent-cfu-no-store` | probe crash @time=10000 | **pass**, `EMBENCH_VERIFY_PASS` |
| (b) MD5 design + `cfu_conformance.elf` + explicit flags | probe crash, 0 verdicts | **`CFU_CONFORMANCE PASS commands=4/4 cases=12 failed=none`** |
| (h) store-only (`--agent-cfu-no-load`) | pass | pass |

The (b) result also settles the original run's verdict: its design was
correct — the conformance test passes 12/12 once the platform bug is fixed.

## 6. Blind verification contract: a passing conformance rung that proves nothing

Run `20261003-090854-136683-d98e5be9` (embench `md5sum`) failed at `sim` after
four design repairs. `hw_conformance` reported `PASS commands=4/4 cases=9` on
every round while the accelerated build computed `1785464593` / `97127136`
instead of the reference `871789492`. None of the nine cases could fail:

- `md5_config_reset`: `verify: "a == a"` — an operand compared with itself.
- `md5_load_vector`: `verify: "(a | b) == 0u"` with the single case
  `args: [0, 0]` — an expression built only from its own arguments, evaluated
  only at the zero boundary.
- `md5_compress_block`: `verify: "probe_marker == 1u"` where the same `setup`
  wrote `probe_marker = 1u` — the oracle decided its own outcome.
- `md5_read_state_word`: a `reference` that returned the standard IV table,
  checked after a plain `config_reset` — the compression result was never
  observed.

Two independent defects survived all four repairs: the kernel configured the CFU
with `new_len / 64` while compressing `ceil(new_len / 64)` blocks (the
truncating formula came from the ISA contract itself, `08_isa/cfu_isa.yaml`),
and the fourth repair replaced a correct dynamic rotate with a fixed-shift mux
that omitted MD5 shift constants 4 and 6. Adding those two cases and using ceil
division passes (`EMBENCH_VERIFY_PASS result=871789492`, 4.19x); either defect
alone fails.

Harness conclusions (2026-10-03):

- The implement stage has no simulation capability, so its only functional
  signal is the oracle it authors itself. A self-fulfilling oracle turns the
  whole ladder into a rubber stamp until `sim`, four rungs later.
- Freezing the oracle after its first delivery removed the only path the model
  had to strengthen a blind contract: `write_conformance` answered
  "conformance delivery is frozen; oracle edits are not allowed". The oracle is
  now editable in every round (a repair must still submit its structured
  diagnosis before the first oracle edit), and `conformance.validate_oracle`
  rejects the four lazy shapes above plus an all-zero case set.
- Every command's complete stdout/stderr is persisted under its stage's
  `logs/` directory and is enumerable by the agent, so a wrong result can be
  compared against the last passing run instead of guessed from a bounded tail.

## 7. False negative: a wrong oracle reference failing correct hardware

Run `20261005-073745-638229-d33e4b45` (embench `md5sum`, `gpt-5.6-terra`) finished
`complete` with `5.07x` and used **4/4** design repairs. Three of the four were
`hw_conformance` rounds, and the last one was not a hardware defect at all.

The oracle's scalar reference hand-transcribed `md5.c`'s K table and dropped one
entry: `static const uint32_t k[64] = { … }` held 63 initializers, so every later
constant shifted and the expected digest was wrong. C says nothing about that —
`gcc`/`clang -Wall -Wextra -Wmissing-field-initializers` emit no diagnostic for a
partially initialised array — and the harness preflight is `-fsyntax-only`, so the
oracle validated clean for three consecutive rounds:

| round | oracle `k[]` entries | DUT `got` | oracle `ref` |
| --- | --- | --- | --- |
| 15:48 fail | 63 | 0xe8ea5432 | 0xecfe3828 |
| 15:52 fail | 63 | 0xf6c5d553 | 0xecfe3828 |
| 15:55 fail | 63 | **0xd98c1dd4** | 0xecfe3828 |
| 15:59 pass | 64 | — | — |

`0xd98c1dd4` / `0x04b2008f` are the canonical MD5("") h0/h1, so the third failure
was a **false negative**: the disabled DUT was already correct while the oracle
said otherwise. The agent diagnosed exactly that (`root_cause: … the failing
test's scalar reference has an erroneous MD5 K table`), but the framework fought
it in three ways.

- `verify/conformance.py` set `oracle_failure` only for delivery/parse/build
  problems, so a completed differential mismatch was unconditionally
  `repair_kind="design"` / `repair_scope="design"`. `implement` then **required** a
  hardware edit ("the current failures are hardware-side but no hardware target
  was edited") and the round made a semantically neutral refactor of correct RTL
  to satisfy the gate.
- `submit_repair_diagnosis` rejected the correct diagnosis twice. The model cited
  the rung name `hw_conformance` (not the minted id), then an empty list; both
  rejections appended "these are already resolved and must not be re-fixed:
  `fail_hw_build_93b956145a91`" — a stale failure the model had never cited. It
  spent rounds 6-10 of 17 grepping the run directory for the real id.
- `ConformanceDelivery.write` refused any revision while the diagnosis was
  pending, so the *already correct* oracle written in round 7 was rejected on
  ordering alone and had to be written again in round 11.

Harness conclusions (2026-10-05):

- A differential mismatch attributes nothing. `oracle_failure` and
  `oracle_unattributed` are now distinct: a completed mismatch enters
  `repair_scope: conformance`, may repair either side, and forces no hardware
  edit; an oracle-only delivery refunds the design slot and charges the
  answer-repair pool instead (bounded by `--max-answer-repairs`). A watchdog/hang
  with no verdict stays design-scope.
- The diagnosis gate is a *submission* gate, not a write gate: the oracle may be
  staged first and the diagnosis filed after, so tool ordering cannot cost a
  round. `submit_repair_diagnosis` accepts the failing rung name, lists the
  current ids, and only calls out ids the model actually cited.
- A model-authored reference is unvalidated ground truth, so the rung must not
  read a mismatch as a hardware verdict. The data half is removed from the model
  entirely: `conformance_data` generates the boundary sweep and the random
  vectors from a fixed seed and owns the byte block the DUT reads, so the rung can
  no longer be passed by a degenerate input set (`20261005-073745` declared one
  zero-length message and never transferred a source byte).
- The reference *semantics* were still the model's C, so the harness now offers the
  workload's own pristine scalar implementation instead: `conformance_scalar_sources`
  puts `workspace/embench_<bench>/reference/{src,support}` (plus the benchmark's
  `-D` set) on the include path of both the syntax preflight and the target build.
  `#include "beebsc.c"` + `#include "md5.c"` and `ref_md5()` reads the harness data
  the DUT read; `--gc-sections` drops `benchmark_body`, so the build stays a single
  translation unit with one `main`. The oracle is told to read the file, re-init the
  Beebs bump heap per helper (`free_beebs` never reclaims) and never include
  `support/main.c`. It is offered rather than required: a config/reset/ack command
  has no workload counterpart.
- Case data keeps its own ceiling: `conformance_data.CASE_BYTE_BUDGET` (2048 bytes
  per command) keeps the full-block case first, so a `buffer: 1024` oracle cannot
  turn the rung into a mini-benchmark.
