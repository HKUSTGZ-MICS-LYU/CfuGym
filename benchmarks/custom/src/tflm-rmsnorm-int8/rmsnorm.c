/* Custom integer RMSNorm, not an upstream TFLM operator. Each row uses
   epsilon = 1 in squared input units. Gain is signed Q6; output is Q5. */
#include "rmsnorm_cases.h"
#define LOCAL_SCALE_FACTOR 1

static RmsInputs data[TFLM_COUNT(shapes)];
static int8_t output[TFLM_COUNT(shapes)][128];

void initialise_benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) generate(&shapes[i], &data[i]);
}

static void rmsnorm_int8(const RmsShape *s, const RmsInputs *a, int8_t *out) {
  for (int row = 0; row < s->rows; ++row) {
    const int8_t *x = a->x + row * s->width;
    uint32_t sum = s->width;
    for (int k = 0; k < s->width; ++k) sum += x[k] * x[k];
    /* Floor the RMS in Q8. Split before shifting to stay within uint32. */
    uint32_t q16 = (sum / s->width << 16) + ((sum % s->width) << 16) / s->width;
    uint32_t rms = 0;
    for (uint32_t bit = 32768; bit; bit >>= 1) {
      uint32_t trial = rms | bit;
      if (trial * trial <= q16) rms = trial;
    }
    for (int k = 0; k < s->width; ++k) {
      int32_t num = x[k] * a->gain[k] * 128;
      int32_t y = ((num < 0 ? -num : num) + rms / 2) / rms;
      out[row * s->width + k] = tflm_sat8(num < 0 ? -y : y);
    }
  }
}

int benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i)
    rmsnorm_int8(&shapes[i], &data[i], output[i]);
  return 0;
}

void warm_caches(int heat) {
  while (heat-- > 0) benchmark();
}

int verify_benchmark(int result) {
  if (result != 0) return 0;
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) {
    RmsInputs fresh;
    generate(&shapes[i], &fresh);
    int n = shapes[i].width;
    for (int base = 0; base < shapes[i].rows * n; base += n) {
      int64_t energy = 0;
      for (int k = 0; k < n; ++k) {
        int v = fresh.x[base + k];
        if (data[i].x[base + k] != v || data[i].gain[k] != fresh.gain[k]) return 0;
        energy += 1 + v * v;
      }
      /* Integer Newton iteration from above; round by signed remainder. */
      int32_t square = energy * 65536 / n;
      int32_t d = 65536;
      while (d > square / d) d = (d + square / d) / 2;
      for (int k = 0; k < n; ++k) {
        int p = fresh.x[base + k] * fresh.gain[k] * 128;
        int y = p / d;
        if (2 * (p % d) >= d) ++y;
        if (2 * (p % d) <= -d) --y;
        if (output[i][base + k] != (y < -128 ? -128 : y > 127 ? 127 : y)) return 0;
      }
    }
  }
  return 1;
}
