# CfuGym-Bench design

**Build a grader that works without an agent first.** A human, a script, a coding CLI and the reference solver should get the same verdict for the same task revision and submitted bytes. Keep CFU co-design as the first specialist track. Use an ordinary software repair task to catch hardware assumptions in the core.

**Runnable now:** [OpenCode × Embench local pilot](pilot.md), [standalone checks](../agents/README.md) and the [reference solver](../agents/LEGACY.md). Use `python3 -m cfubench` from the checkout. The numbered documents below describe the target architecture, not the current CLI or a production trust guarantee.

| Decision | Document |
| --- | --- |
| What should we build or reuse? | [01 · Architecture](01-architecture.md) — SWE-bench, HWE-Bench, Harbor and existing code boundaries |
| What is a task or a submission? | [02 · Contracts](02-contracts.md) — a worked repair task, patch, receipt and reporting rules |
| How do we grade an agent with a shell? | [03 · Sandbox](03-sandbox.md) — isolation, immutable submissions, fault handling and negative tests |
| How do we integrate a new agent? | [04 · Agents and prompts](04-agents.md) — CLI, SDK, Harbor, finalization and fair comparisons |
| How do we preserve hardware evidence? | [05 · CFU track](05-cfu.md) — legacy replay versus a new hidden-input task |
| What changes first? | [06 · Migration](06-migration.md) — cleanup decisions, implementation order and release criteria |
| How do we expose the real CPU/SoC and SpinalHDL sources safely? | [07 · Platform mounts](07-platform-mounts.md) — sanitized platform snapshots, toolchains, self-test versus official grading |
| How do we add Claude Code, Codex and DSH headless? | [10 · More agents plan](10-more-agents-plan.md) — adapter boundary, per-CLI recipes, proxy/image work and staged verification |

## Submission lifecycle

```text
Public task + clean workspace + budget
                 ↓
      Agent works and tests freely
                 ↓
Offline patch → Validate scope → Freeze bytes → Issue receipt
                                                   ↓
                             Rebuild in a fresh worker
                                                   ↓
                           Compare observations outside it
                                                   ↓
                             Result + evidence → Report
```

First milestone: accept the [worked patch](02-contracts.md), fail a regression and reject an unauthorized edit. Then prove that direct workspace edits produce the same candidate digest. Add real CLIs and hardware tools only after that. The tiny task tests infrastructure; it is not evidence of model capability.

Keep the problem, resources, deliverables and scoring rules fixed. Leave the solving process open. Do not require `CfuDesignState`, a particular reasoning trace, ISA design steps, JSON answers or a minimum tool count. Never expose the whole development checkout to an untrusted agent.
