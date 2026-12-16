# 02 · Task, submission and result contracts (proposed v0.1)

[Overview](README.md) · [Trust boundaries](03-sandbox.md) · [Agent integration](04-agents.md)

## 1. Publish once, run many times

A task freezes inputs, allowed deliverables and executable acceptance rules. A batch names all samples in advance. Each sample may have at most one final submission. Regrade the same submission any number of times **without calling the model again**.

```text
Author tree (never publish wholesale)   Release service (outside the agent)
tasks/<id>/task.json                    release.lock.json   versions, digests, signature
           instruction.md               judge/<id>/         rules, hidden inputs, expected outputs
           workspace/                   controls/<id>/      known-good, bad and regression cases
           public_tests/                batches/<batch>/    plans, receipts and verdicts
```

`task.json` is our public format, not Harbor TOML. Resolve environment names through the release lock, never floating image tags. Version 0.1 accepts exact relative paths to regular files only. No directory globs, deletions, renames or file-mode changes.

```json
{
  "schema": "task/1",
  "id": "smoke/overlap",
  "version": "1.0.0",
  "instruction": "instruction.md",
  "workspace": "workspace",
  "public_tests": "public_tests",
  "environment": "python312-offline",
  "judge": "int-stdout/1",
  "deliverables": [{"path": "overlap.py", "required": true, "max_bytes": 8192}],
  "limits": {"solve_s": 300, "grade_s": 30, "cpu": 1, "memory_mib": 512, "pids": 64, "disk_mib": 128},
  "score": {"rule": "all-required/1", "require_change": true}
}
```

- **Release lock:** pin the public manifest, baseline tree, upstream commit and recursive gitlinks, dependencies, build arguments, image digests, judge, policy and score versions. Commit to the entire hidden set with a secret random salt; do not expose hashes of low-entropy answers individually. `task_digest` hashes the canonical task entry excluding its own digest and signature. Never rebind a version. Check references, reproducibility and licenses; distribute build instructions instead of assets without redistribution rights.
- **Batch plan:** freeze the task lock digest, track, agent recipe and version, budgets, repeat count, sample order/seeds and retry policy. The controller assigns `sample_id` in advance; each retry gets an `attempt_id`. Submitters cannot choose a replacement sample. Agent or custom prompt changes create a new recipe. Instruction, baseline, environment, case or rule changes create a new task revision.
- **Validation:** require UTF-8 JSON. Reject duplicate keys, unknown fields or versions, invalid types and excess resource requests. Use RFC 8785 canonical JSON for hashed objects. Version 1 accepts only safe integers as numbers; derive ratios from raw counts. Hash file bytes without normalizing line endings.

## 2. A worked repair task

This public **protocol test vector** intentionally includes the solution. Never count it as a hidden leaderboard case. The complete instruction is:

> Fix `overlap.py` to print the length of the intersection of half-open integer intervals `[a,b)` and `[c,d)`. The four command-line integers are between −10⁹ and 10⁹, with a≤b and c≤d. Print one decimal integer followed by a newline. Example: `python3 overlap.py 0 2 2 5` should print `0`. Only `overlap.py` is collected. Exit normally to submit.

The baseline contains four lines, LF endings and one final newline (89 bytes):

```python
import sys

a, b, c, d = map(int, sys.argv[1:])
print(max(0, min(b, d) - max(a, c) + 1))
```

Offline input can use the three SWE-bench fields. The evaluator supplies `--release` and `--batch`; never load a task from a path in the prediction. This example plans one sample per task. For repeated samples, require explicit `sample_id` values instead of inferring them from row order.

```jsonl
{"instance_id":"smoke/overlap","model_name_or_path":"fixture/gold","model_patch":"diff --git a/overlap.py b/overlap.py\n--- a/overlap.py\n+++ b/overlap.py\n@@ -1,4 +1,4 @@\n import sys\n \n a, b, c, d = map(int, sys.argv[1:])\n-print(max(0, min(b, d) - max(a, c) + 1))\n+print(max(0, min(b, d) - max(a, c)))\n"}
```

| Input `a b c d` | Expected | Baseline | Purpose |
| --- | ---: | ---: | --- |
| `0 2 2 5` | 0 | 1 | Public failure: touching endpoints |
| `-4 2 -2 5` | 4 | 5 | Negative coordinates; reject a fix for touching endpoints only |
| `1 1 0 8` | 0 | 1 | Empty interval |
| `0 1 3 4` | 0 | 0 | Preserve correct behavior on disjoint intervals |

Run `python3 -I -B /work/overlap.py a b c d` with the pinned interpreter in a restricted worker, using a fresh process for each case. Check exit status, output cap and exact stdout. Compare expected values outside the worker; do not import the candidate. Removing `+ 1` is the positive control. Constant zero, removing `max(0, …)` and empty output must fail. Repair tasks must demonstrate both a real baseline failure and a correct fix without regressions. [Optimization tasks](05-cfu.md) use different admission criteria.

## 3. Two inputs, one receipt

1. **Managed:** collect every declared path from a read-only snapshot, including untracked files. Do not trust the Git index. Keep scratch files under `/scratch`, outside the submission tree. **Offline:** apply a text patch strictly to the declared public baseline in isolation. Check preimages, paths and changes. No fuzzy matching, three-way merges or hooks. File bundles go through the same checks.
2. Compare against the baseline. Reject unauthorized changes, missing required files, invalid types, excess bytes or violation of `require_change`. Never discard unauthorized edits silently. Sort the complete `files` manifest by path, including unchanged required files. Missing optional files inherit the baseline; omission does not delete them. Store raw bytes by digest.
3. `candidate_digest = sha256(canonical_json(files))` identifies **answer bytes**, not the author, time or tools. This receipt excerpt corresponds to the positive control above:

```json
{
  "files": [{"path":"overlap.py","sha256":"sha256:6f620324a27731e927014c95d2ffea32b7818457e2de7d9c9ee71ce855a2f6c4","size":85}],
  "candidate_digest":"sha256:9f4663c7326308a3abd00c1f1799968ed94da16e81e3edd1766b5fb15bce10f3"
}
```

4. `receipt/1` includes `batch_id, sample_id, attempt_id, task_digest, recipe_digest, source, declaration, files, candidate_digest`. The controller signs and atomically persists the canonical record. `source` is `managed` or `external`. Identical redelivery for a sample returns the prior receipt; conflicting content is rejected. Log failed collection without a partial receipt. Verify signatures and content on every replay.
5. Do not cache verdicts by default. Deterministic intermediate cache keys must include task, candidate, execution profile, judge, seed set, platform and toolchain digests. Replay must support bypassing caches. Never transfer scores across tasks or baselines solely because source bytes match.

## 4. Results and aggregation

Each planned sample has one final `result/1` record. Keep attempts, regrades and evidence separately without overwriting history. Required fields: `batch_id, sample_id, evaluation_id, task_digest, receipt_digest, status, reason, resolved, metrics, evidence_digest, usage`. Use `null` when no receipt exists. Distinguish solve time, grading time and proxy-metered tokens. Missing usage is `null`, not zero. Never publish hidden inputs or full private logs.

| `status` | `resolved` | Meaning |
| --- | --- | --- |
| `passed` | true | All mandatory conditions met |
| `failed` | false | Wrong answer, regression, build failure, missed performance target or identified agent failure; detail in `reason` |
| `invalid` | false | Missing, empty, draft, malformed, unauthorized or tampered submission |
| `timeout` | false | Solver or candidate exceeded its budget; record the phase |
| `infra_error` | null | Confirmed platform fault. Hold ambiguous cases for review rather than automatically granting another attempt. |

Compute success per task, then macro-average. Publish planned and decided counts and all status counts. For outstanding infrastructure gaps, report per-task bounds `[passes/planned, (passes+gaps)/planned]` and macro-average the bounds. Withhold final rankings. Reject a batch with duplicate or unknown IDs and report line numbers. Missing rows after the deadline count as missing submissions. Compare identical task locks, isolation grades and budgets; report external answers separately.

For `n` independent fresh starts with `c` successes, `pass@k = 1 − C(n−c,k)/C(n,k)`. Report unavailable for incomplete samples or `n < k`. One success in three gives `pass@2 = 2/3`. Edits in one session, regrades and platform retries are not independent samples. Keep legacy `pass@k_budget` separate. Do not add cycles, cost and test success into a single cross-domain score.
