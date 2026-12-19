# CfuGym-Bench leaderboard

Static, client-side viewer for reviewed **single-submit, Yosys** results. Without a
`leaderboard/results.json` input both suites remain empty.

## Local preview

From the repository root, with Python 3.12:

```sh
python3 -m pip install PyYAML typing-extensions
python3 -m unittest leaderboard.test_build
python3 -m leaderboard.build
python3 -m http.server 8000 --bind 127.0.0.1 --directory leaderboard/_site
```

Open <http://127.0.0.1:8000/> or open the generated `index.html` directly.
Rerun the builder after changes. No submodules, model credentials, npm build,
inference or simulation required. All browser assets are local.

## GitHub Pages

1. Merge into the default branch (`agent_v2` in this checkout). The
   [publish workflow](../.github/workflows/leaderboard.yml) builds on relevant
   pushes. You can also run **Actions → Publish leaderboard → Run workflow**
   on the default branch. Allow Actions to write repository contents.
2. Once `gh-pages` exists, choose **Settings → Pages → Deploy from a branch →
   gh-pages → / (root)** and save. Keep the branch source used for ScalaDoc;
   the workflow writes only the `leaderboard/` subdirectory, not the root.
3. Check `https://<owner>.github.io/<repo>/leaderboard/` after Pages builds.
   For this repository: <https://hkustgz-mics-lyu.github.io/CfuGym-Bench/leaderboard/>.

## Add reviewed summaries

Add `leaderboard/results.json` with `full` and/or `mini` arrays. An omitted
suite remains empty. Each array item has this shape
(only one task shown; all tasks in the [preset](../cfubench/embench.py) are required):

```json
{
  "model": "Model version",
  "provider": "Provider / organisation",
  "agent": "Agent version",
  "language": "verilog",
  "reasoning_effort": "high",
  "plan_first": true,
  "prices": {"input": 2, "cached": 0.5, "output": 8},
  "results": {
    "nettle-sha256": {
      "status": "passed",
      "reference_cycles": 200000,
      "cfu_cycles": 100000,
      "num_cells": 10000,
      "usage": {"input_tokens": 150000, "cached_input_tokens": 20000, "output_tokens": 12000}
    }
  }
}
```

Only publish sanitized summaries. Never commit workspaces, raw grade reports,
prompts, secrets or logs. This is **not** a grader: the maintainer must verify
one sealed attempt per task, the same platform, image, budgets and protocol,
and exclude local drift, Vivado, repair and optimize runs before export.

- Copy `config.hw_lang` to `language` and `config.plan_first` to `plan_first`
  from the batch summary. Plan means the separate `--plan-first` phase, not
  whether the model happened to write a plan. Use the proxy usage record's
  `config.reasoning_effort` for `reasoning_effort`, or `"off"` when thinking
  was explicitly disabled. If either setting is unknown, omit it or use `null`
  (shown as `—`). Different effort or Plan settings are separate configurations.
- `provider` is the serving organisation or endpoint label (for example
  `HKUST(GZ)`). It is shown as its own column and participates in configuration
  uniqueness; omit it or use `null` if unknown.
- Use `status` from the final grade, cycles from `gates.sim` and `num_cells`
  from `gates.cost`. A pass needs ≥1.05× and ≤100,000 cells. `failed`, `invalid`,
  `timeout`, `budget_exhausted` and `no_submission` earn zero; resolve
  infrastructure errors first.
- Use `timeout` for the wall-clock solve limit (60 min by default) and
  `budget_exhausted` for the token/call budget (20M tokens by default). Use
  `no_submission` only when an agent finishes without sealing and neither
  budget was exhausted. Keep the usage for all failed attempts.
- Use proxy `usage` including cached tokens in the input total; `prices` are
  snapshot USD per million tokens. Omit unknown prices or usage for **N/A**.
  Include failed attempts. The leaderboard shows summed `input_tokens` (cached
  included) and `output_tokens`, plus per-task counts in the details view.
  Missing usage makes that total **N/A**. Full averages 19 scores; Mini uses
  stratum weights for scores only. Token and cost totals always sum the actual
  tasks. See Methodology in the UI.
- CSV exports the current filtered rows, one line per task with repeated suite
  aggregates. Sum `task_input_tokens`, `task_output_tokens` and
  `task_cost_usd`, not the repeated aggregate columns.

## Assets

Inter Latin variable font via Fontsource ([OFL](web/assets/inter-license.txt));
model marks from [Lobe Icons](https://github.com/lobehub/lobe-icons)
([MIT](web/assets/icons-license.txt)); GitHub mark from
[Simple Icons](https://simpleicons.org/) (CC0). Trademarks belong to their owners.
