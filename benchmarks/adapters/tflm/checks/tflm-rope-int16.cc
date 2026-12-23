#include <cmath>
#include <complex>
#include <cstdio>
#include "../../../custom/src/tflm-rope-int16/rope.c"

static int quantize(long double x) {
  long y = std::lround(x);
  return y < -32768 ? -32768 : y > 32767 ? 32767 : y;
}

int main() {
  initialise_benchmark();
  int result = benchmark();
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) {
    int16_t x[128];
    generate(&shapes[i], x);
    int n = shapes[i].width;
    for (int p = 0; p < shapes[i].positions; ++p) {
      for (int d = 0; d < n; d += 2) {
        long double angle = p / std::pow(10000.L, (long double)d / n);
        int c = quantize(32768 * std::cos(angle)), s = quantize(32768 * std::sin(angle));
        const int16_t *table = phase[p][d * 16 / n];
        int k = p * n + d;
        std::complex<long double> z(x[k], x[k + 1]);
        auto y = z * std::complex<long double>(c, s) / 32768.L;
        if (table[0] != c || table[1] != s || output[i][k] != quantize(y.real()) ||
            output[i][k + 1] != quantize(y.imag())) {
          std::fprintf(stderr, "RoPE case %u position %d dim %d: got (%d,%d) expected (%d,%d)\n",
                       i, p, d, output[i][k], output[i][k + 1], quantize(y.real()), quantize(y.imag()));
          return 1;
        }
      }
    }
  }
  return !verify_benchmark(result);
}
