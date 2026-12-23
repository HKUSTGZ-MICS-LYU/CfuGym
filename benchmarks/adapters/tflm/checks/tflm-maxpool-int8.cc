#include <cstdio>
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/pooling.h"
#include "../../../custom/src/tflm-maxpool-int8/maxpool.c"

int main() {
  using namespace tflite::micro;
  initialise_benchmark();
  int result = benchmark();
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    const auto& s = cases[i];
    PoolParams p{};
    p.filter_height = p.filter_width = s.filter;
    p.stride_height = p.stride_width = s.stride;
    p.padding_values.height = p.padding_values.width = s.pad;
    p.quantized_activation_min = s.low;
    p.quantized_activation_max = s.high;
    int32_t in[] = {1, s.h, s.w, s.channels};
    int32_t out[] = {1, s.oh, s.ow, s.channels};
    int8_t ref[sizeof output[0]]{};
    reference_integer_ops::MaxPool(p, RuntimeShape(4, in), input[i],
                                  RuntimeShape(4, out), ref);
    for (int j = 0; j < s.oh * s.ow * s.channels; ++j)
      if (ref[j] != output[i][j]) {
        std::fprintf(stderr, "MaxPool seed=%u index=%d expected=%d got=%d\n",
                     s.seed, j, ref[j], output[i][j]);
        return 1;
      }
  }
  if (verify_benchmark(result)) return 0;
  std::fprintf(stderr, "MaxPool target verification failed\n");
  return 1;
}
