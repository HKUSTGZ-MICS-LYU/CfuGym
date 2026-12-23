/* TFLM Transpose: four input axes; perm[d] names output axis d's source. */
#include "tflm_cases.h"
#define LOCAL_SCALE_FACTOR 1

typedef struct {
  int32_t dims[4], perm[4];
  uint32_t seed;
} TransposeCase;

static const TransposeCase cases[] = {
    {{1, 12, 12, 8}, {0, 3, 1, 2}, 157},
    {{2, 5, 7, 3}, {2, 0, 3, 1}, 307},
    {{1, 1, 13, 17}, {0, 1, 3, 2}, 751},
};
static int8_t input[TFLM_COUNT(cases)][12 * 12 * 8];
static int8_t output[TFLM_COUNT(cases)][12 * 12 * 8];

void initialise_benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    const int32_t *d = cases[i].dims;
    uint32_t state = cases[i].seed;
    for (int j = 0; j < d[0] * d[1] * d[2] * d[3]; ++j)
      input[i][j] = tflm_i8(&state);
  }
}

static void transpose_int8(const TransposeCase *s, const int8_t *in, int8_t *out) {
  int pitch[4] = {0, 0, 0, 1};
  for (int i = 2; i >= 0; --i) pitch[i] = pitch[i + 1] * s->dims[i + 1];
  const int32_t *p = s->perm, *d = s->dims;
  for (int a = 0; a < d[p[0]]; ++a)
    for (int b = 0; b < d[p[1]]; ++b)
      for (int c = 0; c < d[p[2]]; ++c) {
        int base = a * pitch[p[0]] + b * pitch[p[1]] + c * pitch[p[2]];
        for (int k = 0; k < d[p[3]]; ++k)
          *out++ = in[base + k * pitch[p[3]]];
      }
}

int benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i)
    transpose_int8(&cases[i], input[i], output[i]);
  return 0;
}

void warm_caches(int heat) {
  while (heat-- > 0) benchmark();
}

int verify_benchmark(int result) {
  if (result != 0) return 0;
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    const TransposeCase *s = &cases[i];
    uint32_t state = s->seed;
    int n = 1;
    for (int k = 0; k < 4; ++k) n *= s->dims[k];
    for (int j = 0; j < n; ++j) {
      int coord[4], flat = j;
      for (int k = 3; k >= 0; --k) {
        coord[k] = flat % s->dims[k];
        flat /= s->dims[k];
      }
      int dst = 0;
      for (int k = 0; k < 4; ++k) {
        int axis = s->perm[k];
        dst = dst * s->dims[axis] + coord[axis];
      }
      int v = tflm_i8(&state);
      if (input[i][j] != v || output[i][dst] != v) return 0;
    }
  }
  return 1;
}
