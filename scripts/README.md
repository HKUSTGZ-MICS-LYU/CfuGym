# Hardware shell presets

Run from the repository root using `bash <path>`. These scripts are development shortcuts, **not** a sandbox. Check the ISA, CPU configuration and ELF before invoking sbt. Generation can replace root-level artifacts.

## Documented entry points

The [validation guide](../skills/cfu-designer/references/validation-flow.md) and [BNRV instructions](../README_BNRV_SoC.md) still refer to these root paths:

- [gen_soc.sh](../gen_soc.sh): generate a MiCo SoC.
- [sim_soc.sh](../sim_soc.sh): run an ELF with a fixed BitNet preset.
- [sim_soc_bnrv.sh](../sim_soc_bnrv.sh): select BitNet quantization and version.
- [sim_soc_bncfu.sh](../sim_soc_bncfu.sh): configure BNCFU width, pipeline and quantization options.

## Moved presets

Only the path changed. Replace `bash <old-name> ...` with `bash scripts/legacy/<old-name> ...` without changing the working directory or arguments. These presets are not interchangeable.

| Script | Inputs and distinguishing behavior |
| --- | --- |
| [gen_soc_elf.sh](legacy/gen_soc_elf.sh) | First argument is the RAM initialization ELF. |
| [gen_test.sh](legacy/gen_test.sh) | Fixed 64-bit VPU/L2 generation preset. |
| [sim_test.sh](legacy/sim_test.sh) | Fixed 32-bit MiCo simulation using `sw/dummy.elf`, which must already exist. |
| [sim_cacheless_mico.sh](legacy/sim_cacheless_mico.sh) | TestBench with an ELF and no L1 switches. |
| [sim_small_mico.sh](legacy/sim_small_mico.sh) | TestBench with an ELF, L1 caches and BTB. |
| [sim_high_mico.sh](legacy/sim_high_mico.sh) | TestBench with an ELF, two lanes and two-way L1 caches. |

The old `run_docker.sh` pulled an unpinned image, mounted the checkout and launched a privileged desktop. It was retired rather than presented as an isolation option. [Historical source](../docs/README.md#recovering-retired-material) remains available. The upstream Docker build helpers and CI scripts are separate and unchanged.
