#pragma once
#include "tflm_cases.h"

typedef struct { int rows, width; uint32_t seed; } RmsShape;
static const RmsShape shapes[] = {{3, 15, 17}, {4, 32, 43}, {2, 64, 89}};
typedef struct { int8_t x[128], gain[64]; } RmsInputs;

static void generate(const RmsShape *s, RmsInputs *a) {
  uint32_t state = s->seed;
  for (int k = 0; k < s->width; ++k) a->gain[k] = tflm_i8(&state);
  for (int j = 0; j < s->rows * s->width; ++j) a->x[j] = tflm_i8(&state);
  if (s->width == 15) {
    /* Silent row and two isolated peaks, including both saturation signs. */
    for (int j = 0; j < 2 * s->width; ++j) a->x[j] = 0;
    a->x[s->width] = -128;
    a->x[s->width + 1] = 127;
    a->gain[0] = a->gain[1] = 127;
  }
}
