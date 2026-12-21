# Prompt writing rules

This document is the source of truth for task instructions and runtime prompts in
CfuGym-Bench. Keep prompt text, tests and documentation aligned when changing it.

## Scope and owners

| Prompt | Owner | Purpose |
| --- | --- | --- |
| Task instruction | `cfubench/embench.py` (`Task.instruction`) | Public, versioned task contract sent to the solver |
| Plan phase prefix | `cfubench/opencode.py` (`PLAN_PHASE_PREFIX`) | Read-only planning before implementation |
| Build phase prompt | `cfubench/opencode.py` (`BUILD_PHASE_PROMPT`) | Continue the same session into implementation |
| Stop nudge | `cfubench/opencode.py` (`STOP_NUDGE_PROMPT`) | Ask the same session to finish and seal a candidate |
| Repair feedback | `cfubench/repair.py` (`feedback_instruction`) | Bounded host-judge verdict for the repair/optimize track |
| Budget notice | `cfubench/llm_proxy.py` (`format_budget_instruction` and reminders) | Host-injected budget context and progress reminders |
| Extra instructions | `cfubench/runs.py` (`prepare`, `--prompt-file`) | Optional user-supplied UTF-8 instructions appended to the task |

The task instruction is recorded verbatim in `recipe.json`. Prompt changes are protocol
changes: update tests and documentation with the same change.

## Core rules

1. **Bare and self-contained.** Send the versioned task instruction and fixed environment
   information only. Do not inject research notes, the legacy solver `SYSTEM_PROMPT`, skills,
   analysis reports, previous failures, or private verifier material.
2. **Rules visible, answers hidden.** State the full input domain, ABI, editable paths, tools,
   tests, resource limits and scoring formula. Never include hidden test cases, hidden driver
   bodies, or expected answers.
3. **No solution recipe.** Give a suggested workflow, not a prescribed algorithm, ISA design,
   tool sequence, data structure or implementation style. Do not mandate internal state,
   reasoning traces, JSON answers or a minimum tool count.
4. **One contract, many agents.** Keep the task instruction independent of any CLI, model,
   provider or agent implementation. Agent-specific launch details belong in adapters, not in
   the task text.
5. **Deterministic where it matters.** Do not include per-run IDs, timestamps, random values or
   paths that vary between runs. Run-scoped paths may be provided by fixed environment
   variables or fixed sandbox paths.
6. **Never ask the user for approval.** Managed runs are headless and non-interactive. Prompt
   text must not ask the user to confirm, approve, choose, or clarify anything, and must not
   tell the solver to wait for permission. Interactive approval is disabled at the runtime
   boundary (`--approval-policy never` / bypass-approval settings in the managed sandbox).
   If an operation is outside the allowed tools or workspace, the solver must treat it as a
   boundary error, not as a request for approval.
7. **Host notices are not user requests.** Budget warnings, stop nudges and repair feedback
   are host-generated context. Label them as such and never phrase them as a new task or a
   direct user instruction.
8. **Truthful verification claims.** Public `selftest` uses a public verifier stub. Official
   grading restores the authoritative verifier and hidden inputs. State that passing public
   checks is necessary but not sufficient, and never tell the solver to weaken or bypass checks.

## Task instruction layout

Use this order so the contract is easy to scan and compare across tasks:

1. **Title and Goal** — task name, hardware language, target ISA/parameters, correctness
   requirement, cell budget/cost backend, required speedup and target frequency.
2. **Workspace and constraints** — exact editable file list, scratch directory location,
   preservation of behavior/interfaces/placeholder comments, prohibition on hard-coding,
   requirement that both hardware and workload sources change, required intrinsic/datapath
   contract, read-only platform boundaries, and closed-network/web-tool rules.
3. **Verification and submission** — `bench check` semantics, public `selftest` modes and
   limits, optional task-specific `self_test` line, then the mode-specific submission policy
   below.
4. **Suggested workflow (not a solution recipe)** — short numbered generic steps: inspect,
   design a general datapath and matching workload, run public checks, and seal the best
   candidate before the budget or timeout.

Always state that a sealed submission is required for scoring, that a normal exit also seals
the current files if the solver did not submit explicitly, and that no Git commit or report is
required.

### Submission wording by mode

- **Single-submit** (`round_number`/`max_rounds` absent or `max_rounds <= 1`): state that there
  is only one official submission, ask for a strong PPA design above the floor rather than a
  placeholder, and tell the solver to refine only when measurements show clear headroom.
- **Multi-round, non-final** (`round_number < max_rounds`): state the round number, total
  rounds, and remaining rounds; tell the solver to seal a verified candidate so bounded
  host-judge feedback can guide later PPA optimization.
- **Multi-round, final** (`round_number == max_rounds`): state that this is the final round,
  no rounds remain, and the solver must seal the best verified, highest-PPA candidate while
  avoiding risky last-minute rewrites.

Never describe a multi-round run as single-submit or vice versa.

## Runtime prompt rules

### Plan-first phase

- The plan agent runs with `/work` read-only and without the `bench` control socket.
- The plan prefix must forbid workspace edits, build/submit commands and sealing during
  planning, and list the expected plan contents: target hot loop and correctness invariants,
  CFU interface/datapath and estimated cell cost, exact editable files, verification commands
  and success criteria, and main risks.
- The plan phase and implementation phase share one session, workspace, proxy budget and
  overall timeout.

### Build phase and stop nudge

- The build prompt tells the solver the plan phase is complete, to execute the plan, follow
  the original boundaries, implement both hardware and workload changes, run public checks and
  seal a valid candidate with `bench submit`.
- The stop nudge is sent only after an unsealed run where the workspace still fails validation
  or has no submission. It must include the concrete validation reason, repeat the editable
  boundaries, forbid hard-coding or weakening verification, and again require `bench submit`
  before exit.
- Continuation is bounded by count, remaining time, budget state, session availability and a
  control socket. Do not treat a continuation as a new task or a new problem statement.

### Repair/optimize track

- Label repair feedback as a separate explicit track, not the default one-submit benchmark.
- Include only whitelisted verdict metrics; never include logs, hidden verifier source,
  hidden drivers or expected outputs.
- State whether the previous submission passed or failed, instruct the smallest useful change,
  preserve correctness/interfaces, and forbid hard-coding expected results.

### Budget and boundary notices

- Host budget context lists wall-clock timeout, LLM call/token/cost budgets and any
  track-wide limit, clearly marked as host-injected context rather than a user request.
- Progress reminders use a consistent convergence schedule (converge around 50%, finalize by
  75%, seal by 90%) and must not ask the solver to weaken verification or hard-code results.
- Prompts must not request network access, web/search tools, host filesystem access or
  unlisted editable paths; those boundaries are fixed by the sandbox and grading protocol.

## Review checklist

- [ ] The instruction states the goal, exact editable files, verification limits and scoring
      threshold without leaking hidden material.
- [ ] The suggested workflow is generic and does not prescribe a solution or internal design.
- [ ] Single-submit, multi-round and final-round wording matches the run mode exactly.
- [ ] No sentence asks the user for approval, confirmation, clarification or a choice.
- [ ] Plan/build/stop-nudge/repair/budget prompts remain consistent with the task contract and
      do not contradict each other.
- [ ] Prompt changes update the focused tests in `agents/tests/test_benchmark_pilot.py` (and
      any repair-track tests) and keep `recipe.json` reproducibility intact.
