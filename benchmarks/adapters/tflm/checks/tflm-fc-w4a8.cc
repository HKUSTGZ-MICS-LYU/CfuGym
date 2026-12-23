#include <cstdio>
#include <cstring>
#include "tensorflow/lite/micro/kernels/internal/portable_tensor_utils.cc"
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/fully_connected.h"
#include "../../../custom/src/tflm-fc-w4a8/fc.c"

int main() {
  using namespace tflite::micro;
  initialise_benchmark();
  warm_caches(1);
  if (!verify_benchmark(benchmark())) {
    std::fprintf(stderr, "W4A8 target verification failed\n");
    return 1;
  }
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) {
    const auto& s = shapes[i];
    const auto& a = inputs[i];
    int8_t weights[MAX_OUTPUTS * MAX_INPUTS], expected[MAX_BATCH * MAX_OUTPUTS];
    tensor_utils::UnpackDenseInt4IntoInt8(reinterpret_cast<const int8_t*>(a.packed),
                                         s.outputs * s.inputs, weights);
    FullyConnectedParams p{};
    p.input_offset = s.input_offset;
    p.output_offset = s.output_offset;
    p.output_multiplier = 1 << 30;
    p.output_shift = 1 - s.bits;
    p.quantized_activation_min = -128;
    p.quantized_activation_max = 127;
    const int32_t x[] = {s.batches, s.inputs}, w[] = {s.outputs, s.inputs};
    const int32_t y[] = {s.batches, s.outputs};
    reference_integer_ops::FullyConnected(
        p, RuntimeShape(2, x), a.x, RuntimeShape(2, w), weights,
        RuntimeShape(1, &s.outputs), a.bias, RuntimeShape(2, y), expected);
    if (std::memcmp(expected, output[i], s.batches * s.outputs)) {
      std::fprintf(stderr, "W4A8 mismatch case %u seed=%u\n", i, s.seed);
      return 1;
    }
  }
  return 0;
}
