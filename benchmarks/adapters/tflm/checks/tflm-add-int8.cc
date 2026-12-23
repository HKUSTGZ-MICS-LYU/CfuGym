#include <cstdio>
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/add.h"
#include "../../../custom/src/tflm-add-int8/add.c"

int main() {
  using namespace tflite::micro;
  initialise_benchmark();
  int result = benchmark();
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    const auto& s = cases[i];
    ArithmeticParams p{};
    p.input1_offset = s.x_offset;
    p.input2_offset = s.y_offset;
    p.output_offset = s.out_offset;
    p.left_shift = 20;
    p.input1_multiplier = p.input2_multiplier = p.output_multiplier = 1 << 30;
    p.input1_shift = s.x_scale == 2 ? 0 : -1;
    p.input2_shift = s.y_scale == 2 ? 0 : -1;
    p.output_shift = -17 - s.bits;
    p.quantized_activation_min = -128;
    p.quantized_activation_max = 127;
    int8_t ref[sizeof output[0]]{};
    RuntimeShape shape(1, &s.n);
    reference_integer_ops::Add(p, shape, x[i], shape, y[i], shape, ref);
    for (int j = 0; j < s.n; ++j)
      if (ref[j] != output[i][j]) {
        std::fprintf(stderr, "Add seed=%u index=%d expected=%d got=%d\n",
                     s.seed, j, ref[j], output[i][j]);
        return 1;
      }
  }
  if (verify_benchmark(result)) return 0;
  std::fprintf(stderr, "Add target verification failed\n");
  return 1;
}
