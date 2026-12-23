#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/depthwise_conv.h"
#include "../../../custom/src/tflm-dwconv3x3-int8/dwconv.c"
#include "check_conv.h"

static bool check(const ConvShape& s, const ConvInputs& a, const int8_t* actual) {
  DepthwiseParams p{};
  p.depth_multiplier = s.outputs / s.inputs;
  return compare(s, a, actual, p, shape({1, 3, 3, s.outputs}), [](auto&&... args) {
    reference_integer_ops::DepthwiseConvPerChannel(args...);
  });
}

int main() {
  initialise_benchmark();
  int result = benchmark();
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i)
    if (!check(shapes[i], data[i], output[i])) return 1;
  if (!verify_benchmark(result)) {
    std::fprintf(stderr, "dwconv3x3 target verifier failed\n");
    return 1;
  }
  // Single-column inputs, including multiplier 4.
  for (int m = 1; m <= 4; ++m) {
    ConvShape s{5, 1, 2, 2 * m, 1, 1, 128, -27, 0x4321u + m};
    ConvInputs a{};
    int8_t actual[MAX_PIXELS * MAX_OUTPUTS]{};
    generate(&s, 1, &a);
    dwconv3x3(&s, &a, actual);
    if (!check(s, a, actual)) return 1;
  }
  return 0;
}
