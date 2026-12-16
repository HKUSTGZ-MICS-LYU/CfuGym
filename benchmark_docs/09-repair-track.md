# 09 · Future repair track (opt-in multi-round submissions)

Status: design only. The default `cfubench` protocol remains one sealed
submission and one hidden grade; a repair track is not implemented yet.

## Why it is separate

The default benchmark keeps hidden grading out of the solver loop. `bench
check` and `selftest` provide public preflight evidence, `bench submit` seals
the answer, and `grade --image` runs once after solving. Even a sanitized
hidden verdict such as `speedup_floor` is a probing signal, so returning J's
report to the solver would turn the default protocol into an iterative
oracle-probing experiment. See [03-sandbox.md](03-sandbox.md) and
[02-contracts.md](02-contracts.md).

The legacy `--max-iters` belongs to the old in-process CfuDesignAgent repair
loop. It is not the same contract as a sealed cfubench submission and must not
be silently added to `grade`.

## Proposed opt-in contract

- Add an explicit controller command such as
  `python3 -m cfubench repair --task ... --max-rounds N ...` (or an explicit
  `run --track repair` flag), separate from `run`/`grade` defaults.
- Pre-register before round 1: round count, wall/token/artifact budgets,
  feedback whitelist, final-score selection rule (`last` or `best`), and that
  results are labelled as the repair track rather than the default benchmark.
- Each round creates a new immutable run directory and receipt, seeded from the
  previous candidate workspace. A round cannot overwrite an earlier receipt.
- Never expose hidden verifier source, private driver source, raw logs or
  unbounded gates. The feedback whitelist may contain only the frozen verdict
  fields explicitly allowed by the repair-track contract; public self-test
  evidence can be returned without exposing hidden cases.
- Controller records one `repair.json` with per-round run ID, receipt digest,
  sanitized feedback digest, grade-report path, budget usage and the
  pre-registered final selection.
- If hidden-style feedback is enabled, the track and report metadata mark
  `track: "repair"` and `hidden_feedback: true`; do not mix these results with
  single-submit benchmark results.

## Implementation order

1. Finish the P3 single-round acceptance matrix and isolation hardening.
2. Add a pure feedback sanitizer and its disclosure tests: no verifier marker,
   no private source, no logs, bounded JSON.
3. Add the opt-in round controller with immutable receipts, budget accounting,
   deterministic round IDs and final-selection tests.
4. Run a real API smoke repair only after the single-round path is accepted and
   the feedback sanitizer is tested.
