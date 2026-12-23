#include <cstdio>
#include "tensorflow/lite/micro/kernels/internal/reference/softmax.h"
#include "../../../custom/src/tflm-softmax-int8/softmax.c"

static bool check(const SoftmaxCase& s, const int8_t *in, const int8_t *actual) {
  using namespace tflite::micro;
  SoftmaxParams params{};
  params.input_multiplier = 1 << 30;
  params.input_left_shift = 27 - s.fraction;
  params.diff_min = -(31 << (s.fraction - 1));
  int32_t dims[] = {s.rows, s.depth};
  RuntimeShape shape(2, dims);
  int8_t expected[MAX_SIZE];
  reference_ops::Softmax(params, shape, in, shape, expected);
  for (int j = 0; j < s.rows * s.depth; ++j) {
    if (actual[j] == expected[j]) continue;
    std::fprintf(stderr, "Softmax 2^-%d depth=%d index=%d: got %d expected %d\n",
                 s.fraction, s.depth, j, actual[j], expected[j]);
    return false;
  }
  return true;
}

int main() {
  initialise_benchmark();
  int result = benchmark();
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i)
    if (!check(cases[i], input[i], output[i])) return 1;
  uint32_t seed = 8167;
  for (int f = 3; f <= 5; ++f) {
    for (int depth = 1; depth <= MAX_DEPTH; ++depth) {
      SoftmaxCase s = {3, depth, f, seed};
      int8_t in[MAX_SIZE], actual[MAX_SIZE];
      for (int j = 0; j < s.rows * depth; ++j) in[j] = tflm_i8(&seed);
      softmax_int8(&s, in, actual);
      if (!check(s, in, actual)) return 1;
    }
  }
  return !verify_benchmark(result);
}
