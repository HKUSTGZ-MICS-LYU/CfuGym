#include <cmath>
#include <cstdio>

#include "../../../custom/src/tflm-rfft-int16/rfft.c"

int main() {
  initialise_benchmark();
  const int result = benchmark();
  const long double tau = 2 * std::acos(-1.0L);
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    const int n = 1 << cases[i].log_n;
    for (int k = 0; k <= n / 2; ++k) {
      long double sum[2] = {};
      for (int j = 0; j < cases[i].length; ++j) {
        const long double angle = tau * j * k / n;
        sum[0] += input[i][j] * std::cos(angle);
        sum[1] -= input[i][j] * std::sin(angle);
      }
      for (int part = 0; part < 2; ++part) {
        const int ref = std::floor(sum[part] / n + 0.5L);
        const int actual = output[i][2 * k + part];
        if (actual != ref) {
          std::fprintf(stderr, "N=%d bin=%d part=%d got %d, DFT expected %d\n",
                       n, k, part, actual, ref);
          return 1;
        }
      }
    }
  }
  if (!verify_benchmark(result)) {
    std::fprintf(stderr, "RFFT target verifier failed\n");
    return 1;
  }
  return 0;
}
