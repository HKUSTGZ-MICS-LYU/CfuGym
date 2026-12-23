/* Custom adjacent-pair RoPE, not an upstream TFLM operator. Input and
   output share scale and zero point 0. Coefficients are signed Q15. */
#include "rope_cases.h"
#define LOCAL_SCALE_FACTOR 1

static int16_t data[TFLM_COUNT(shapes)][128], output[TFLM_COUNT(shapes)][128];

void initialise_benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) generate(&shapes[i], data[i]);
}

static int16_t round_q15(int32_t acc) {
  int32_t y = (acc + (acc < 0 ? -16384 : 16384)) / 32768;
  return y < -32768 ? -32768 : y > 32767 ? 32767 : y;
}

static void rope_int16(const RopeShape *s, const int16_t *x, int16_t *out) {
  int stride = 32 / s->width;
  for (int p = 0; p < s->positions; ++p) {
    for (int j = 0; j < s->width / 2; ++j) {
      int k = p * s->width + 2 * j;
      int32_t c = phase[p][j * stride][0], sn = phase[p][j * stride][1];
      /* |c| + |sn| <= 46342, so both sums and rounding fit int32. */
      out[k] = round_q15(x[k] * c - x[k + 1] * sn);
      out[k + 1] = round_q15(x[k] * sn + x[k + 1] * c);
    }
  }
}

int benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i)
    rope_int16(&shapes[i], data[i], output[i]);
  return 0;
}

void warm_caches(int heat) {
  while (heat-- > 0) benchmark();
}

int verify_benchmark(int result) {
  if (result != 0) return 0;
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) {
    int16_t fresh[128];
    generate(&shapes[i], fresh);
    int n = shapes[i].width;
    for (int k = 0; k < shapes[i].positions * n; ++k) {
      if (data[i][k] != fresh[k]) return 0;
      const int16_t *cs = phase[k / n][((k % n) & ~1) * 16 / n];
      int64_t acc = (int64_t)fresh[k] * cs[0] +
                    (int64_t)fresh[k ^ 1] * ((k & 1) ? cs[1] : -cs[1]);
      /* Check the inverse rounding interval, open at ties toward zero.
         Saturated endpoints have no outer bound. */
      int y = output[i][k];
      int64_t error = acc - y * 32768;
      if (y > -32768 && error < -16384 + (y <= 0)) return 0;
      if (y < 32767 && error > 16384 - (y >= 0)) return 0;
    }
  }
  return 1;
}
