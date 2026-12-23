#include <cstdio>
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/logistic.h"
#include "../../../custom/src/tflm-logistic-int8/logistic.c"

static bool check(const LogisticCase& s, const int8_t *in, const int8_t *actual) {
  int8_t expected[256];
  tflite::micro::reference_integer_ops::Logistic(
      s.zero, 15 << (s.fraction - 1), 1 << 30, 28 - s.fraction, s.size, in, expected);
  for (int j = 0; j < s.size; ++j) {
    if (actual[j] == expected[j]) continue;
    std::fprintf(stderr, "Logistic 2^-%d zp=%d x=%d: got %d expected %d\n",
                 s.fraction, s.zero, in[j], actual[j], expected[j]);
    return false;
  }
  return true;
}

int main() {
  initialise_benchmark();
  int result = benchmark();
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    if (!check(cases[i], input[i], output[i])) return 1;
    LogisticCase s = cases[i];
    s.size = 256;
    int8_t in[256], actual[256];
    for (int j = 0; j < 256; ++j) in[j] = j - 128;
    logistic_int8(&s, in, actual);
    if (!check(s, in, actual)) return 1;
  }
  return !verify_benchmark(result);
}
