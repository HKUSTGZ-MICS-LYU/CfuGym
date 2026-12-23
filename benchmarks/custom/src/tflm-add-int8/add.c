/* Elementwise TFLM Add, no broadcast. Input scales in quarters, output
   scale 2^bits quarters. The Q31 input rescalings are exact after <<20. */
#include "tflm_cases.h"
#define LOCAL_SCALE_FACTOR 1

typedef struct {
  int n, x_offset, y_offset, out_offset, x_scale, y_scale, bits;
  uint32_t seed;
} AddCase;

static const AddCase cases[] = {
    {512, 0, 0, 0, 2, 2, 1, 71},
    {315, -7, 19, -11, 1, 2, 2, 179},
    {97, 128, -127, 43, 2, 1, 1, 811},
};
static int8_t x[TFLM_COUNT(cases)][512], y[TFLM_COUNT(cases)][512];
static int8_t output[TFLM_COUNT(cases)][512];

void initialise_benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    uint32_t state = cases[i].seed;
    for (int j = 0; j < cases[i].n; ++j) {
      x[i][j] = tflm_i8(&state);
      y[i][j] = tflm_i8(&state);
    }
  }
}

static void add_int8(const AddCase *s, const int8_t *a, const int8_t *b, int8_t *out) {
  const int rounding = 1 << (s->bits - 1);
  for (int j = 0; j < s->n; ++j) {
    int sum = (a[j] + s->x_offset) * s->x_scale + (b[j] + s->y_offset) * s->y_scale;
    out[j] = tflm_sat8(((sum + rounding) >> s->bits) + s->out_offset);
  }
}

int benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i)
    add_int8(&cases[i], x[i], y[i], output[i]);
  return 0;
}

void warm_caches(int heat) {
  while (heat-- > 0) benchmark();
}

int verify_benchmark(int result) {
  if (result != 0) return 0;
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    const AddCase *s = &cases[i];
    uint32_t state = s->seed;
    for (int j = 0; j < s->n; ++j) {
      int a = tflm_i8(&state);
      int b = tflm_i8(&state);
      if (a != x[i][j] || b != y[i][j]) return 0;
      int32_t lhs = (a + s->x_offset) * (1 << 20) / (4 / s->x_scale);
      int32_t rhs = (b + s->y_offset) * (1 << 20) / (4 / s->y_scale);
      int shift = 31 + 17 + s->bits;
      int64_t prod = (int64_t)(lhs + rhs) * (1LL << 30);
      int v = ((prod + (1LL << (shift - 1))) >> shift) + s->out_offset;
      if (v > 127) v = 127;
      if (v < -128) v = -128;
      if (output[i][j] != v) return 0;
    }
  }
  return 1;
}
