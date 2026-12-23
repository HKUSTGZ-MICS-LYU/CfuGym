/* INT8 BatchMatMul(adj_y=false): A[H,M,N] x V[H,N,D] -> context[H,M,D]. */
#include "av_cases.h"
#define LOCAL_SCALE_FACTOR 1

static AvInputs inputs[TFLM_COUNT(shapes)];
static int8_t output[TFLM_COUNT(shapes)][2 * 8 * MAX_DEPTH];

void initialise_benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i)
    generate(&shapes[i], &inputs[i]);
}

static void batch_matmul_av(const AvShape *s, const AvInputs *x, int8_t *out) {
  for (int h = 0; h < s->heads; ++h) {
    for (int m = 0; m < s->rows; ++m) {
      int32_t acc[MAX_DEPTH] = {0};
      const int8_t *a = x->a + (h * s->rows + m) * s->tokens;
      for (int n = 0; n < s->tokens; ++n) {
        const int8_t *v = x->v + (h * s->tokens + n) * s->depth;
        for (int d = 0; d < s->depth; ++d)
          acc[d] += (a[n] + 128) * (v[d] + s->v_offset);
      }
      /* Q31 multiplier 2^30, shift -7: single rounding by 1/256. */
      for (int d = 0; d < s->depth; ++d)
        *out++ = tflm_sat8(((acc[d] + 128) >> 8) + s->output_offset);
    }
  }
}

int benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i)
    batch_matmul_av(&shapes[i], &inputs[i], output[i]);
  return 0;
}

void warm_caches(int heat) {
  while (heat-- > 0) benchmark();
}

int verify_benchmark(int result) {
  if (result != 0) return 0;
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) {
    const AvShape *s = &shapes[i];
    static AvInputs fresh;
    generate(s, &fresh);
    for (int j = 0; j < s->heads * s->rows * s->tokens; ++j)
      if (fresh.a[j] != inputs[i].a[j]) return 0;
    for (int j = 0; j < s->heads * s->tokens * s->depth; ++j)
      if (fresh.v[j] != inputs[i].v[j]) return 0;
    for (int j = 0; j < s->heads * s->rows * s->depth; ++j) {
      int row = j / s->depth;
      int base = (row / s->rows) * s->tokens;
      int64_t sum = 0;
      for (int n = 0; n < s->tokens; ++n)
        sum += (fresh.a[row * s->tokens + n] + 128) *
               (fresh.v[(base + n) * s->depth + j % s->depth] + s->v_offset);
      int64_t y = ((sum * (1LL << 30) + (1LL << 37)) >> 38) + s->output_offset;
      if (y < -128) y = -128;
      if (y > 127) y = 127;
      if (output[i][j] != y) return 0;
    }
  }
  return 1;
}
