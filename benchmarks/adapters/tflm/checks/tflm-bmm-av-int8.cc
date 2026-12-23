#include "bmm_reference.h"
#include "../../../custom/src/tflm-bmm-av-int8/av.c"

int main() {
  initialise_benchmark();
  int result = benchmark();
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) {
    const auto& s = shapes[i];
    std::vector<int8_t> vt(s.heads * s.depth * s.tokens);
    for (int h = 0; h < s.heads; ++h)
      for (int d = 0; d < s.depth; ++d)
        for (int n = 0; n < s.tokens; ++n)
          vt[(h * s.depth + d) * s.tokens + n] =
              inputs[i].v[(h * s.tokens + n) * s.depth + d];
    if (!check_bmm(s.heads, s.rows, s.depth, s.tokens, inputs[i].a, vt.data(),
                   output[i], 128, s.v_offset, s.output_offset, 1 << 30, -7)) return 1;
  }
  if (!verify_benchmark(result)) {
    std::fprintf(stderr, "AV target verification failed\n");
    return 1;
  }
  return 0;
}
