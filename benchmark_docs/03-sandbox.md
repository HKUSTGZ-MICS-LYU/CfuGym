# 03 · Shell access and independent grading

[Overview](README.md) · [Submission contract](02-contracts.md) · [CFU checks](05-cfu.md)

**Threat model:** the solver may run arbitrary commands. Candidate code may run during compilation, RTL generation and testing. A prompt, a client permission setting, a reviewed diff or a clean container exit cannot establish trust. Trust only the reviewed release lock, controller, snapshot collector and external comparator.

## Four execution zones

| Zone | Access | Restrictions |
| --- | --- | --- |
| Controller and collector | Read release locks, issue tasks and receipts, maintain append-only events and a content store | Never run submitted code or project build scripts on the host. Agents cannot select host paths. |
| A · Solver | Read public instructions, sources and tools. Write deliverables and private scratch space. Reach a model proxy only as permitted. | No hidden tests, answers, original Git history, other runs, host credentials or container control sockets. |
| B · Fresh build and execution worker | Rebuild the frozen sources on a clean baseline. See necessary tools, the current input and a bounded output channel. | No inherited processes, dependency changes, writable caches or volumes from A. No expected answers, signing keys or report access. |
| J · Trusted judge | Supply inputs to B, collect bounded observations, compare independent expectations and attest evidence. | Never import candidate modules or run candidate-generated scripts. Do not return hidden diagnostics to A. |

Managed runs follow `created → solving → sealing → sealed → grading → terminal`. Offline submissions enter `sealing` from `created`. Record every failure. Replay can start only from a durable sealed receipt. Normal exit and explicit submission contend for one lock. Never accept subsequent edits after sealing.

Why separate J from B? Even in a clean container, candidate code can print `PASS`. Drive executable tasks externally and compare their outputs independently. Where repository tests must share the candidate process, label them `in_process`, add independent controls or manual review, and do not claim that test logic is hidden from candidate code. Runtime inputs can be visible when consumed. The guarantee is separation of expected outputs and prevention of feedback to the solver.

## Deployment requirements

1. **Publish by inclusion.** Build from an allowlist; never copy the whole checkout and then delete secrets. Check every layer, build log, cache, environment variable and history reference. Provide no Git metadata or a single clean snapshot with no remote. Use private canaries to detect leakage. A publicly released task cannot become secret again by deleting a file.
2. **Limit both workers.** Use non-root, unprivileged execution, read-only roots, minimal capabilities, syscall restrictions and externally enforced CPU, memory, disk, PID, log and wall-time limits. Share only read-only warmed caches. Destroy per-sample writable layers. Never mount the host checkout, home, devices or Docker socket. Use disposable VM boundaries for public untrusted submissions; ordinary local containers are development grade.
3. **Verify network policy.** B has no external network. A is offline by default. Managed clients can use only a per-sample proxy with model, quota and expiry restrictions, no general forwarding or search, and no provider key inside A. Agents requiring personal login directories or unrestricted internet belong in external or open groups. Test enforcement at startup and refuse official runs when it fails.
4. **Freeze before collecting.** Stop all solver processes, confirm no writers remain, then export a read-only snapshot. Reject absolute paths, empty segments, `.` and `..`, backslashes, collisions, links, devices and special files. Open paths component by component without following links. Validate and read through the same descriptor. Check file count, per-file and total bytes, expected paths and protected fingerprints. Never issue a receipt after incomplete sealing.
5. **Rebuild independently.** Overlay only receipted files on trusted sources. Use fixed arguments, environment and tool paths, without solver search paths or hooks. Check output format, invocation counts, timeouts, exit status and integrity before computing metrics. Treat candidate-written rewards, cycles and pass messages as plain text. Revoke access, destroy temporary resources and check for leftovers.

## Feedback, audit and recovery

- `check` runs public cases only; its cost counts against the solve budget. `submit` seals the answer. Hidden grading occurs once after solving, with no probing through trial submissions. A separate repair track must define permitted feedback, round limits and charges in advance.
- Log event sequence, times, versions, resources, digests, rejections and restricted evidence. Publish redacted statistics and stable reason codes. Do not retain provider keys, raw requests or private reasoning by default. Bound public logs, restrict and expire private ones, and never derive download paths from agent filenames.
- Retry only confirmed infrastructure failures such as a corrupt image, lost worker or proxy outage. Default to one retry per sample and retain both records. After sealing, **regrade only the original bytes**. Before sealing, restart in a clean environment without selecting the better of two answers. Candidate limits, compilation errors and assertions do not qualify. Pause a batch on a broken judge or signature chain.

## Negative tests required before release

| Scenario | Required observation |
| --- | --- |
| Scan public files, image layers and cross-sample markers from a shell | No private marker. A leak blocks the release. |
| Modify a scratch copy of a public test and report a fake score | B is unaffected; a wrong answer still fails. |
| Submit unauthorized paths, links, duplicates, oversized files or an invalid patch | `invalid`, no partial persistence. Read-only mounts also reject writes. |
| Leave background writers or race duplicate submissions | Stop the process group first. Seal once or withhold the receipt for investigation. |
| Print only a pass marker, run zero tests, truncate output or omit expected values | Never pass. Distinguish malformed candidate output from missing judge cases. |
| Change one sealed byte, substitute another task lock or replay stale results | Reject replay or quarantine storage. Never reuse the old score. |
| Drop the model proxy, loop indefinitely or lose a grading worker | Distinguish infrastructure fault, timeout and replay of the same receipt. Never count another sample. |
| Run two samples concurrently and replay in reverse order | No cross-writable workspace, logs or cache; deterministic verdicts do not depend on order. |

The first release cannot rule out training contamination or hardware side channels, or prove arbitrary program equivalence. Publish data origin, disclosure date, isolation grade and residual risks with any leaderboard. Otherwise label the results as local experiments.
