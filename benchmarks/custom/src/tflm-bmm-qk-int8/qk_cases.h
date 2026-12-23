#pragma once
#include "tflm_cases.h"

typedef struct {
  int heads, rows, tokens, depth;
  int q_offset, k_offset, output_offset, shift;
  uint32_t seed;
} QkShape;

static const QkShape shapes[] = {
    {2, 8, 8, 16, 0, 0, -3, -8, 0xac3101u},
    {1, 5, 11, 13, 11, -9, 5, -7, 0xac3102u},
    {2, 1, 32, 16, -4, 7, 0, -9, 0xac3103u}, /* decode */
};

typedef struct {
  int8_t q[2 * 8 * 16], k[2 * 32 * 16];
} QkInputs;

static void generate(const QkShape *s, QkInputs *a) {
  uint32_t state = s->seed;
  for (int i = 0; i < s->heads * s->rows * s->depth; ++i)
    a->q[i] = tflm_i8(&state);
  for (int i = 0; i < s->heads * s->tokens * s->depth; ++i)
    a->k[i] = tflm_i8(&state);
}
