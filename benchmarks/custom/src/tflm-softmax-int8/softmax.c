/* TFLM INT8 Softmax: beta=1, input scale 2^-fraction, output scale 1/256,
   zero point -128. Last-axis reduction, caching each row's Q0.31 exps. */
#include "softmax_cases.h"
#include "activation_math.h"
#define LOCAL_SCALE_FACTOR 1

static int8_t input[TFLM_COUNT(cases)][MAX_SIZE], output[TFLM_COUNT(cases)][MAX_SIZE];

void initialise_benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) generate(&cases[i], input[i]);
}

static void softmax_int8(const SoftmaxCase *s, const int8_t *in, int8_t *out) {
  int radius = 31 << (s->fraction - 1);  /* -diff_min for Q5.26 */
  int32_t weights[MAX_DEPTH];
  for (int r = 0; r < s->rows; ++r, in += s->depth, out += s->depth) {
    int peak = in[0];
    for (int j = 1; j < s->depth; ++j)
      if (in[j] > peak) peak = in[j];
    uint32_t sum = 0;  /* Q12.19 */
    for (int j = 0; j < s->depth; ++j) {
      int d = peak - in[j];
      weights[j] = d > radius ? 0 : exp_neg_q31(d << (5 - s->fraction));
      sum += ((uint32_t)weights[j] + 2048) >> 12;
    }
    int headroom = __builtin_clz(sum);  /* peak contributes exactly 1 << 19 */
    int32_t scale = reciprocal_q31((sum << headroom) - (1u << 31));
    int shift = 12 - headroom + 23;
    for (int j = 0; j < s->depth; ++j) {
      uint32_t p = mul_q31(scale, weights[j]);
      int q = (p + (1u << (shift - 1))) >> shift;
      out[j] = tflm_sat8(q - 128);
    }
  }
}

int benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i)
    softmax_int8(&cases[i], input[i], output[i]);
  return 0;
}

void warm_caches(int heat) {
  while (heat-- > 0) benchmark();
}

int verify_benchmark(int result) {
  if (result) return 0;
  /* Pinned integer Softmax outputs, independently checked on host. */
  static const int8_t expected[TFLM_COUNT(cases)][MAX_SIZE] = {
    {
      -77, -77, -77, -77, -77, 39, -128, -95, -114, -86, -128, -128,
      -128, 127, -128,
    },
    {
      -112, -112, -112, -112, -112, -112, -112, -112, -112, -112, -112, -112,
      -112, -112, -112, -112, 14, -128, -125, -118, -128, -128, -36, -127,
      -128, -127, -128, -127, -128, -121, -128, -128, -127, -128, 11, -128,
      -128, -13, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
      -128, -128, -113, -114, -127, -128, -128, 27, -127, -128, -59, -128,
      -128, -128, -128, -128,
    },
    {
      -120, -120, -120, -120, -120, -120, -120, -120, -120, -120, -120, -120,
      -120, -120, -120, -120, -120, -120, -120, -120, -120, -120, -120, -120,
      -120, -120, -120, -120, -120, -120, -120, -120, -120, -72, -128, -96,
      -128, -128, -124, -128, -127, -75, -128, -127, -128, -128, -127, -127,
      -128, -125, -127, -120, -128, -127, -128, -101, -92, -122, -128, -126,
      -108, -128, -128, -126, -128, -128, -98, -127, -128, -128, -128, -127,
      -128, -128, -125, -127, -128, -128, -128, -118, -120, -106, -85, -128,
      -128, -103, -128, -128, -121, -105, -127, -127, -92, -120, -128, -127,
      -96, -128, -128,
    },
    {
      127,
    },
  };
  int8_t fresh[MAX_SIZE];
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    generate(&cases[i], fresh);
    for (int j = 0; j < cases[i].rows * cases[i].depth; ++j)
      if (input[i][j] != fresh[j] || output[i][j] != expected[i][j]) return 0;
  }
  return 1;
}
