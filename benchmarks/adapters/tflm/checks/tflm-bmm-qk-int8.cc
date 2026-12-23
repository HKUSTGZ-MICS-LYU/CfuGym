#include "bmm_reference.h"
#include "../../../custom/src/tflm-bmm-qk-int8/qk.c"

int main() {
  initialise_benchmark();
  int result = benchmark();
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) {
    const auto& s = shapes[i];
    if (!check_bmm(s.heads, s.rows, s.tokens, s.depth, inputs[i].q, inputs[i].k,
                   output[i], s.q_offset, s.k_offset, s.output_offset,
                   3 << 29, s.shift)) return 1;
  }
  if (!verify_benchmark(result)) {
    std::fprintf(stderr, "QK target verification failed\n");
    return 1;
  }
  return 0;
}
