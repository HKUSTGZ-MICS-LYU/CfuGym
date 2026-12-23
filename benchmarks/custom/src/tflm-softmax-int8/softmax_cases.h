#pragma once
#include "tflm_cases.h"

typedef struct { int rows, depth, fraction; uint32_t seed; } SoftmaxCase;
static const SoftmaxCase cases[] = {
  {3, 5, 3, 17}, {4, 16, 4, 113}, {3, 33, 5, 701}, {1, 1, 4, 311}
};
enum { MAX_DEPTH = 33, MAX_SIZE = 99 };

static void generate(const SoftmaxCase *s, int8_t *in) {
  uint32_t seed = s->seed;
  for (int j = 0; j < s->rows * s->depth; ++j) in[j] = tflm_i8(&seed);
  if (s->rows > 1) {
    for (int j = 0; j < s->depth; ++j) in[j] = -128;  /* tied maximum */
    in[s->depth] = 127;
    in[s->depth + 1] = -128;
  }
}
