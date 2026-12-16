# BNCFU hardware experiments

These are hardware research tools, not dependencies of the proposed sandbox. Run from the repository root. Start with `python3 tools/bncfu_perf_explore.py --help`; selecting a real experiment may build software, overwrite generated products or start long simulations. See the [validation guide](../skills/cfu-designer/references/validation-flow.md) for prerequisites.

| Retained tool | Role |
| --- | --- |
| [Performance exploration](bncfu_perf_explore.py) | Hardware presets, software workloads and shared definitions imported by both end-to-end drivers. |
| [Design space](bncfu_space_explore.py) | Generate and synthesize SoC configurations. |
| [Block exploration](bncfu_v2_block_explore.py) | Compare BNCFUv2 block-count configurations. |
| [KIVI](bncfu_e2e_kivi_benchmark.py) and [LLaMA](bncfu_e2e_llama_benchmark.py) | Reproduce model-specific work with matching external assets. Inspect model and project paths before running. |

These drivers derive their project root from their location. Keep them together until a replacement reproduces their command arguments, inputs and reports.

## Retired utilities

The earlier nested `hw/VexiiMico` checkout and fixed experiment batches are not part of the current workspace. [Recovery instructions](../docs/README.md#recovering-retired-material) preserve access to all four scripts.

| Old name | Migration |
| --- | --- |
| `bncfu_llama_kivi_opt_compare.py` | Use the performance or LLaMA driver directly; the old wrapper imposed a specific comparison and project sync. |
| `sync_sw_from_project.py` | Use the pinned `sw` submodule. Do not copy an external `project` tree over it. |
| `merge_llama_ablation_results.py`, `llama_ablation_csv_to_tikz.py` | Reproduce the dated backfill and plotting workflow from the original revision with its original CSV inputs. These are not general score aggregators. |
