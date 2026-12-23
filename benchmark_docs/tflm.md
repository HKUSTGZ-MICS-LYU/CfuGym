# TFLM-15: public operator replay

`tflm` selects all 15 tasks. `tflm-mini` selects the five marked **mini**;
neither uses Embench's historical scoring weights. One task means one submitted
software/CFU pair for all its cases. The [catalog](../agents/cfu_design_agent/benchmark/tflm.py)
defines the order and lists shared headers. The [target sources](../benchmarks/custom/src)
are standalone RV32 C kernels, not a MicroInterpreter or whole-model run.

| Task | Mini | Work covered by one invocation |
|---|---|---|
| `tflm-fc-int8` | | Per-channel FC with nonzero offsets, batches and a 31-deep tail |
| `tflm-fc-w4a8` | **mini** | Packed signed weights, low nibble first; unpack once per shape inside timing, including an odd count |
| `tflm-conv3x3-int8` | | NHWC, per-channel scaling, SAME and VALID, strides 1 and 2 |
| `tflm-dwconv3x3-int8` | **mini** | Depth multipliers 1, 2 and 3 with boundary handling |
| `tflm-bmm-qk-int8` | **mini** | Scores from Q × Kᵀ, including single-query decode; no mask or softmax |
| `tflm-bmm-av-int8` | | A × V with synthetic probabilities (zero point −128, scale 1/256) and token-major V |
| `tflm-softmax-int8` | **mini** | Last-axis integer Softmax, β=1, tied maxima and singleton row |
| `tflm-rmsnorm-int8` | | Derived: row normalization, signed Q6 gains and Q5 output |
| `tflm-rope-int16` | | Derived: adjacent-pair rotations with precomputed Q15 coefficients |
| `tflm-add-int8` | | Two quantized inputs, binary scales, saturation, no broadcasting |
| `tflm-logistic-int8` | | Integer sigmoid, nonzero input zero points and clipping boundaries |
| `tflm-maxpool-int8` | | NHWC, VALID/SAME, one-row edge case and activation limits |
| `tflm-svdf-int8` | | Stateful sequence, ranks 1–3; reset per sequence, verify each output and final history |
| `tflm-rfft-int16` | **mini** | Derived: normalized real FFT for 16, 32 and 64 points, including 25→32 zero padding |
| `tflm-transpose-int8` | | Four-axis permutations, including NHWC→NCHW |

## Reproduce a check

```sh
git submodule update --init --depth 1 -- benchmarks/tflite-micro benchmarks/embench-iot
python3 -m cfubench host-check --suite tflm
python3 -m cfubench list --preset tflm-mini
# With the pilot's initialized sw/MiCo-Lib, platform and Docker toolchain image:
python3 -m cfubench check-baseline --tasks tflm-bmm-qk-int8 --hw-lang verilog --cost-backend yosys
python3 -m cfubench prepare --task tflm-bmm-qk-int8 --hw-lang verilog --cost-backend yosys
```

Follow [the pilot](pilot.md) to submit and grade. `host-check` runs trusted
sources only. It checks the pinned submodule and compares the target corpus to
[native checks](../benchmarks/adapters/tflm/checks) and the [FC driver](../benchmarks/adapters/tflm/reference.cc).
These are fixed configurations, not claims of support for every TFLM parameter.
The two BMM tasks use `(heads, rows, tokens, depth)` = `(2,8,8,16)`,
`(1,5,11,13)` and `(2,1,32,16)`. The AV host oracle adapts V to upstream's
internal layout; the target receives untransposed V. Any packing or layout
change by a candidate must be timed.

## Correctness and timing boundaries

- Inputs use the [shared deterministic generator](../benchmarks/adapters/tflm/common/tflm_cases.h)
  with a public seed per case. Each task owns its shape table and input
  distribution. Prepare data outside timing. One cold `benchmark()` call runs
  the entire corpus; do not report per-shape speedups from this aggregate.
- Use the existing profile build only for hotspots. Score uninstrumented reference
  versus candidate using the same driver, platform and inputs. There is no
  separate TFLM speed threshold or custom verifier masking mechanism.
- After timing, `verify_benchmark` checks input preservation and outputs.
  Softmax, Logistic and RFFT embed expected vectors inside that masked body;
  if changing shapes or seeds, regenerate those expectations and check them
  against the independent host implementations. Keep all shapes within static
  buffer limits. Changing any case requires a new baseline.
- This is public replay, not a hidden test set. In-process checking and source
  integrity checks do not prove generalization or adversarial isolation.

### Derived contracts

RMSNorm uses `d = floor(256 sqrt(mean(x²) + 1))` and saturates
`round(128 x gain / d)` to INT8. RoPE uses position `p`, pair `j`, width `D`,
angle `p × 10000^(-2j/D)` and saturated Q15 cosine/sine. Both round ties away
from zero. RFFT uses radix-2 butterflies with Q30 roots and eight guard bits,
returning interleaved real and imaginary parts of DFT/N for bins 0 through N/2;
ties round toward positive infinity. Its fixed corpus is checked against direct
DFT, **not** against the external KissFFT library. None of these three workloads
claims bit-exact equivalence to an upstream TFLM operator.
