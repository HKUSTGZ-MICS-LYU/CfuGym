# 05 · CFU co-design as a specialist track

[Overview](README.md) · [Sampling and scoring](02-contracts.md) · [Rollout](06-migration.md)

The [current pilot](pilot.md) reuses the 19 Embench fixtures in all three hardware languages. The separate hidden-input task below is a proposal, not part of that set.

## Keep two tracks separate

| | `cfu-replay` — migration control | `cfu-hidden` — proposed new protocol |
| --- | --- | --- |
| Goal | Verify that extracting the grader preserves existing verdicts | Test correctness and speed on unseen legal inputs |
| Inputs | Controlled original project, adapters and fixed fixtures | Public ABI and development cases; independently frozen hidden inputs and generator |
| Evidence | Compare like-for-like builds, platform, protocol and parameters | External comparisons and independent observations in a fresh worker |
| Reporting | Replay actual submissions; do not claim hidden coverage | Version the new ABI and timing boundaries; never backfill old scores |

### Existing measurement rules

- The [Embench adapter](../agents/cfu_design_agent/benchmark/embench.py) and [integrity checks](../agents/cfu_design_agent/benchmark/embench_integrity.py) use `cold_single_invocation_v2`: no warmup and both scale factors set to one. `reference` measures the baseline, instrumented `profile` identifies hotspots, and `cfu` measures the candidate. Do not infer scope from v1 report text.
- The [simulation verdict](../agents/cfu_design_agent/stages/verify/software.py) distinguishes correctness, timing, actual changes, draft status, integrity and the [speed threshold](../agents/cfu_design_agent/flow/gates.py): `reference_cycles * 100 // cfu_cycles >= 105`. A `speedup_floor` outcome may be measurable but is not a pass. Development tests, IR and compilation cannot replace simulation.
- [SoC verification](../agents/cfu_design_agent/stages/verify/soc.py) freezes RTL only under certain conditions, including non-draft status and enabled Vivado costing. Do not assume every old record contains a complete [RTL snapshot](../agents/cfu_design_agent/runtime/rtl_snapshot.py). Check [candidate provenance](../agents/cfu_design_agent/runtime/provenance.py) before attributing measurements.

## First new task: `cfu/popcount-hamming`

The [existing workload](../benchmarks/custom/src/popcount-hamming/popcount_hamming.c) uses a fixed corpus, puts expected constants beside the generator and XORs packed scan results with the winning index. Masking only the body of `verify_benchmark` neither hides the constants nor proves all three outputs separately. Preserve this behavior for replay. Do not distribute the original answer-bearing source in the hidden track.

### Public specification

- Use `n=256` signatures and one query, each 16 consecutive `uint32_t` words aligned to four bytes. Signatures are row-major. Distance is the sum of population counts of wordwise XORs. Report the minimum distance, the **first** index attaining it, and the number of distances **≤ 200**. Do not mutate inputs. Support all legal data, not just the original clusters.
- Provide a read-only `spec.md`, memory map, bus and handshake contract, scalar implementation, development driver and tool versions. Initially allow only Verilog and C. Collect `design/AgentCfuVerilog.v` and `src/kernel.c`. The task supplies a fixed reserved instruction interface, software wrapper and decode constraints. No ISA YAML required. Custom encodings belong in a separate `open-isa` track.

```c
void hamming_scan(const uint32_t *sigs, const uint32_t *query,
                  uint32_t *min_dist, uint32_t *first_index, uint32_t *hits);
```

- With a zero query, all-zero records yield `(0,0,256)` and all-one records yield `(512,0,0)`. Include hidden ties, nonzero first winners, threshold neighbors and exact equality, sparse, dense and random data. Cross-check the scalar reference against an independent implementation before freezing. Use the same cases for every agent in a batch; do not adapt them to results.

### Independent grading sequence

| Step | Required evidence | Reject as a substitute |
| --- | --- | --- |
| 1. Prepare | Pin gitlinks and tools. Mount a read-only platform. Map [design overlays](../agents/cfu_design_agent/runtime/tools.py) into the run copy, compile `src/kernel.c` as a separate unit, and build the baseline separately. | Shared writable checkout or `sw/`; interpolating candidate paths into sbt commands. |
| 2. Check integrity | Verify platform, entry points, driver, linker settings and protected digests. Keep [hardware integrity](../agents/cfu_design_agent/runtime/hardware_integrity.py), [instruction](../agents/cfu_design_agent/runtime/instruction_encoding.py) and [software encoding](../agents/cfu_design_agent/runtime/software_encoding.py) checks where applicable. State language coverage. | Applying whole-file Embench checks unchanged to a new ABI or claiming static semantic proof. |
| 3. Build and freeze | Lock JDK/sbt/SpinalHDL, cross-GCC, Verilator, Yosys and SoC parameters. Record source, ELF, synthesis RTL, ROM, simulation settings and their derivation. Isolate Scala and Amaranth generators as untrusted programs. | Self-reported build logs or a hash of only the top-level module. |
| 4. Verify | Compute expectations externally. Check three outputs, input integrity, termination and [CFU status](../agents/cfu_design_agent/benchmark/cfu_execution.py) per case. Observe meaningful operations and responses in the controlled simulator. | Software-printed `PASS`, self-reported cycles, a single digest or one decorative CFU call. |
| 5. Measure | Cold reset and one invocation per case, identical data, optimization, ISA, memory and platform. Exclude input loading and judging. Include required configuration, data movement and computation. Measure at trusted simulator boundaries and reject missing, nonpositive or implausible counts. | Instrumented profiles, IR estimates, wall time or candidate-selected timing boundaries. |
| 6. Cost | Pin Yosys target, top and arguments. Record the resource vector and scope. Bind simulation and synthesis to the same frozen design with traceable wrappers. Keep licensed Vivado results separate. | Simulation-only RTL for synthesis or pooling standalone, SoC, Yosys and Vivado numbers. |

**Proposed hidden score:** require every case to be correct, integrity checks to pass, actual CFU execution, a changed design and valid timing for every case. Compute `floor(100 × Σreference_cycles / Σcandidate_cycles)`, not a mean of per-case speedups. Initially require at least `105` and a successful Yosys build on the fixed target. Report resources separately without uncalibrated area weights. Retain valid below-threshold observations for diagnosis, not as passes. Never rank invalid or mismatched measurements. Define weights separately for variable-work tasks. Report per-task success, valid coverage and resource/speed tradeoffs, not a mean over surviving fast cases.

**Release gate:** publish only replay diagnostics if outputs or timing cannot be independently observed, build and generation can access expected answers, or no passing control is reproducible. Next add a different output shape such as `median3x3`. Verify each language's generation chain and platform constraints before comparing groups.
