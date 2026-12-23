/* INT8 BatchMatMul(adj_y=true): Q[H,M,D] x K[H,N,D]^T -> scores[H,M,N]. */
#include "qk_cases.h"
#define LOCAL_SCALE_FACTOR 1

static QkInputs inputs[TFLM_COUNT(shapes)];
static int8_t output[TFLM_COUNT(shapes)][2 * 8 * 32];

void initialise_benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i)
    generate(&shapes[i], &inputs[i]);
}

static void batch_matmul_qk(const QkShape *s, const QkInputs *a, int8_t *out) {
  /* Q31 multiplier 3 * 2^29, single rounding. 3 * dot fits in int32. */
  const int bits = 2 - s->shift;
  for (int h = 0; h < s->heads; ++h) {
    for (int m = 0; m < s->rows; ++m) {
      const int8_t *q = a->q + (h * s->rows + m) * s->depth;
      for (int n = 0; n < s->tokens; ++n) {
        const int8_t *k = a->k + (h * s->tokens + n) * s->depth;
        int32_t dot = 0;
        for (int d = 0; d < s->depth; ++d)
          dot += (q[d] + s->q_offset) * (k[d] + s->k_offset);
        int32_t y = (3 * dot + (1 << (bits - 1))) >> bits;
        *out++ = tflm_sat8(y + s->output_offset);
      }
    }
  }
}

int benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i)
    batch_matmul_qk(&shapes[i], &inputs[i], output[i]);
  return 0;
}

void warm_caches(int heat) {
  while (heat-- > 0) benchmark();
}

int verify_benchmark(int result) {
  if (result != 0) return 0;
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) {
    const QkShape *s = &shapes[i];
    static QkInputs fresh;
    generate(s, &fresh);
    for (int j = 0; j < s->heads * s->rows * s->depth; ++j)
      if (fresh.q[j] != inputs[i].q[j]) return 0;
    for (int j = 0; j < s->heads * s->tokens * s->depth; ++j)
      if (fresh.k[j] != inputs[i].k[j]) return 0;
    for (int j = 0; j < s->heads * s->rows * s->tokens; ++j) {
      int row = j / s->tokens;
      int token = (row / s->rows) * s->tokens + j % s->tokens;
      int64_t sum = 0;
      for (int d = 0; d < s->depth; ++d)
        sum += (fresh.q[row * s->depth + d] + s->q_offset) *
               (fresh.k[token * s->depth + d] + s->k_offset);
      int shift = 31 - s->shift;
      int64_t y = (sum * 1610612736LL + (1LL << (shift - 1))) >> shift;
      y += s->output_offset;
      if (y < -128) y = -128;
      if (y > 127) y = 127;
      if (output[i][j] != y) return 0;
    }
  }
  return 1;
}
