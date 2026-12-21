# 04 · Agent and prompt integration

[Overview](README.md) · [Tasks and receipts](02-contracts.md) · [Sandbox requirements](03-sandbox.md)

For the implemented OpenCode adapter and its explicit local grading step, see the [pilot guide](pilot.md). The generic recipes in this document are design targets.

The concrete staged plan for adding Claude Code, Codex and DSH headless adapters is [10 · More agents plan](10-more-agents-plan.md).

## Minimal interface

An agent needs **an instruction, a working directory and a completion signal**. It can read, edit, build, test and explore alternatives in `/work`, with temporary files in `/scratch`. The platform does not interpret conversation history, parse a final summary as a diff or mandate a tool sequence. Public checks, submission and grading have separate owners.

| Route | Intended use | Adapter responsibility |
| --- | --- | --- |
| `predictions` | Human patches, third-party systems, historical output | Bind files or a patch to a task revision. Regrade the answer without certifying solve time or tool permissions. |
| `exec` | Noninteractive CLI, script or in-container SDK wrapper | Declare the executable, arguments, prompt transport and exit behavior. No benchmark SDK required. |
| `harbor` | Existing Codex, Claude Code or OpenHands integrations | Export public tasks, reuse recipes and bind trials to samples. Meet the [runner acceptance test](01-architecture.md#harbor-acceptance-test). |
| `legacy-cfu` | Original LangGraph solver | First export allowed final workspace files as external submissions. Qualify for managed comparisons only after moving to the same public view. |

### Example recipe

This is a proposed interface, not a real vendor command:

```json
{
  "schema":"recipe/1",
  "id":"team-a-cli",
  "adapter":"exec",
  "argv":["/opt/agents/team-a/run", "--non-interactive"],
  "cwd":"/work",
  "prompt_input":"stdin",
  "finish":"on_success_exit",
  "network":"model-proxy-only",
  "prompt_profile":"bare"
}
```

The controller resolves the program and image from a reviewed recipe registry. Do not accept host commands from tasks. Deliver the UTF-8 prompt over stdin, a read-only file or one argv element, never via shell interpolation. Lock the client version, model ID, visible system and extra instruction digests, plugins, inference options and permissions. Record opaque settings as `unknown`; do not claim exact reproducibility. Use proxy metering for token budgets. Unmetered clients can participate only in wall-time groups.

## Three ways to finish, one collector

- **Normal exit (default).** On exit 0 before the deadline, collect the current files. No commit, diff, completion phrase or special tool call is necessary. Exit 0 does not imply correctness. Missing required changes are `invalid`. A nonzero exit before sealing is `failed/agent_exit`; reaching the deadline without sealing is `timeout`.
- **Explicit submission.** `bench submit` sends a finalization request for the current sample only. It accepts no arbitrary paths or grading parameters. The controller freezes files according to its release lock. Later writes, exits or duplicate requests cannot replace the answer. An optional summary and `complete` or `draft` declaration may accompany the request. Default to `complete`; archive drafts without credit. Use `bench check` for public preflight checks.
- **Offline import.** Use the same grader for patches produced elsewhere, with `external` provenance. Only the final answer can be independently reassessed; previous attempts, costs and claimed pass logs are not certified.

The reference solver's `submit_stage` may fire repeatedly. Do not treat every stage event as a final submission or pick the fastest intermediate design. Export the last identifiable, internally consistent source set and declaration. Report ABI mismatches as migration failures.

## Prompt policy

In `bare`, send the versioned `instruction.md` with only fixed environment information. Do not inject research notes, the legacy `SYSTEM_PROMPT`, skills, analysis reports or earlier failures. A [CFU task](05-cfu.md) could say:

> Accelerate nearest-neighbor search over 512-bit signatures. Preserve the minimum distance, first winning index and number of in-radius matches for all legal inputs. Do not modify the inputs, platform or timer. See `/task/spec.md` for the interface, score threshold and public examples. Submit only `/work/design/AgentCfuVerilog.v` and `/work/src/kernel.c`. You may run `bench check`. Exit normally to submit.

The short instruction must still point to a complete input domain, ABI, tools, tests, resource limits and scoring formula. Hide cases and answers, not rules. The solver chooses whether to profile, start with hardware or software, or use subagents.

| Group | Supplied context | Question |
| --- | --- | --- |
| `bare` | Same public problem and interfaces, no extra platform hints; retain native client behavior | Which agent system solves more tasks under equal budgets? |
| `assisted` | Fixed, hashed extra material such as a tutorial or public profile | Does the extra context help in paired runs with the same model and agent? |
| `custom` | Participant prompts, skills, planning and multiple agents under one cumulative limit | What can a custom system achieve? Report permissions and recipe separately. |

For model-only comparisons, hold the agent version, tools, prompt and inference parameters fixed. Different CLIs constitute a system comparison. Never pool different search permissions, accounting methods, external submissions or privileged legacy views.

## Target CLI and acceptance tests

These commands describe a **future CLI**, not something runnable today:

```bash
cfubench validate --release demo-v1
cfubench run --release demo-v1 --task smoke/overlap --recipe fixture-edit --batch online-01
cfubench import --release demo-v1 --batch offline-01 --predictions answers.jsonl
cfubench grade --batch offline-01
cfubench replay --receipt receipts/sample-001.json --no-cache
cfubench report --batch offline-01
```

`run` includes solving, collection and grading; `import` collects only. Test a no-op, a fixed editor, a diff-only script and a second CLI. Check missing submissions, matching digests, truncated logs, nonzero exits and timeouts. Automated tests use offline fakes and fixed files, never live credentials. Run real client integrations separately under explicit limits, recording versions, network checks, failures and actual spend.
