#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/conv.h"
#include "../../../custom/src/tflm-conv3x3-int8/conv.c"
#include "check_conv.h"

static bool check(const ConvShape& s, const ConvInputs& a, const int8_t* actual) {
  return compare(s, a, actual, ConvParams{}, shape({s.outputs, 3, 3, s.inputs}),
                 [](auto&&... args) { reference_integer_ops::ConvPerChannel(args...); });
}

int main() {
  initialise_benchmark();
  int result = benchmark();
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i)
    if (!check(shapes[i], data[i], output[i])) return 1;
  if (!verify_benchmark(result)) {
    std::fprintf(stderr, "conv3x3 target verifier failed\n");
    return 1;
  }
  // Extra single-row cases exercise padding above and below the same pixel.
  for (int n = 1; n <= MAX_INPUTS; ++n) {
    ConvShape s{1, 5, n, 7, 1, 1, -127, 23, 0x1234u + n};
    ConvInputs a{};
    int8_t actual[MAX_PIXELS * MAX_OUTPUTS]{};
    generate(&s, n, &a);
    conv3x3(&s, &a, actual);
    if (!check(s, a, actual)) return 1;
  }
  return 0;
}
