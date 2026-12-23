#include <cmath>
#include <cstdio>
#include "../../../custom/src/tflm-rmsnorm-int8/rmsnorm.c"

int main() {
  initialise_benchmark();
  int result = benchmark();
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) {
    RmsInputs a;
    generate(&shapes[i], &a);
    int n = shapes[i].width;
    for (int row = 0; row < shapes[i].rows; ++row) {
      const int8_t *x = a.x + row * n;
      long double squares = 0;
      for (int k = 0; k < n; ++k) squares += x[k] * x[k];
      long double rms = std::floor(256 * std::sqrt(1 + squares / n)) / 256;
      for (int k = 0; k < n; ++k) {
        long y = std::lround(32 * (x[k] / rms) * (a.gain[k] / 64.L));
        int expected = y < -128 ? -128 : y > 127 ? 127 : y;
        int actual = output[i][row * n + k];
        if (actual != expected) {
          std::fprintf(stderr, "RMSNorm case %u row %d channel %d: got %d expected %d\n",
                       i, row, k, actual, expected);
          return 1;
        }
      }
    }
  }
  return !verify_benchmark(result);
}
