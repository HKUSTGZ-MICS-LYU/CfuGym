# 09 · Future repair track (opt-in multi-round submissions)

Status: implemented as an opt-in command. The default `cfubench` protocol
remains one sealed submission and one hidden grade; the repair track is
`python3 -m cfubench repair ...`.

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

## Implemented opt-in contract

- Add an explicit controller command:

```bash
python3 -m cfubench repair --task crc32 --hw-lang verilog \
  --llm-config deepseek-flash --allow-network --image cfubench/solver:p2 \
  --max-rounds 3 --mode repair --select best --keep-rounds 2 \
  --seed-from best \
  --max-llm-calls 200 --max-total-tokens 5000000
```

`--mode repair` stops after a passing round; `--mode optimize` continues to
`--max-rounds` even after a pass. `--max-llm-calls` and `--max-total-tokens`
are track-wide totals, not per-round limits. `--select best` chooses the
highest-ranked report (passing first, then speedup, then fewer Yosys cells);
`--select last` chooses the final round. The pre-registered rules are written
to the track record before round 1.

`--seed-from best` (default) carries the current best scored candidate into the
next round, so an optimizing round cannot regress the work tree permanently;
`--seed-from last` carries the most recently sealed candidate instead.

- Each round creates a new immutable run directory and receipt, seeded from the
  previous candidate workspace. A round cannot overwrite an earlier receipt.
  The bounded feedback and report copies live under `<track-id>-track/`.
- Only the whitelisted J metrics (`status`, stage/reason, reference/CFU cycles,
  speedup, correctness flags and Yosys cell counts) are returned. Hidden
  verifier source, private driver source, raw logs, raw result values and
  unbounded gate payloads are never included.
- Controller records `repair.json` with per-round run ID, receipt digest,
  sanitized feedback path, report path, usage and budget totals, and the
  final selection.
- Results are labelled as the explicit repair/optimize track and must not be
  mixed with default single-submit benchmark results.
- Storage: every round's `scratch/` and `home/` are removed immediately after
  grading (this includes large sbt/Verilator caches and selftest build trees).
  Only the last `--keep-rounds` round roots plus the current best round are
  retained; older roots are removed while their small report/feedback copies
  remain under the track directory. No images are built by the loop.
- Reports are tagged with `track: {kind: "repair", track_id, mode, round}` and
  are not silently mixed with default single-submit reports.

## Remaining follow-up

The sanitizer and one-round controller tests are in
`agents/tests/test_repair_track.py`. Remaining hardening is to include the
multi-container Zone B split before exposing the repair track to adversarial
solver code; the default single-submit `grade` boundary is unchanged.
