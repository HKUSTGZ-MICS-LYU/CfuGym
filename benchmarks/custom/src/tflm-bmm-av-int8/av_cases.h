#pragma once
#include "tflm_cases.h"

typedef struct {
  int heads, rows, tokens, depth;
  int v_offset, output_offset;
  uint32_t seed;
} AvShape;

static const AvShape shapes[] = {
    {2, 8, 8, 16, 0, 0, 0xb54101u},
    {1, 5, 11, 13, -9, 5, 0xb54102u},
    {2, 1, 32, 16, 7, -3, 0xb54103u}, /* decode */
};

enum { MAX_DEPTH = 16 };
typedef struct {
  int8_t a[2 * 8 * 32], v[2 * 32 * MAX_DEPTH];
} AvInputs;

static void generate(const AvShape *s, AvInputs *x) {
  uint32_t state = s->seed;
  /* Synthetic attention probabilities, zero point -128 and scale 1/256.
     Split two units across distinct bins so no bin can exceed 255. */
  for (int row = 0; row < s->heads * s->rows; ++row) {
    int8_t *a = x->a + row * s->tokens;
    for (int n = 0; n < s->tokens; ++n) a[n] = n < 2 ? -127 : -128;
    for (int j = 2; j < 256; ++j) ++a[tflm_rand(&state) % s->tokens];
  }
  for (int j = 0; j < s->heads * s->tokens * s->depth; ++j)
    x->v[j] = tflm_i8(&state);
}
