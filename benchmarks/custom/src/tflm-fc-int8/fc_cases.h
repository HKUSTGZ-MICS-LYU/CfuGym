#pragma once
#include "tflm_cases.h"

typedef struct {
  int batches, inputs, outputs, input_offset, output_offset;
  uint32_t seed;
} FcShape;

enum { MAX_BATCH = 2, MAX_INPUTS = 128, MAX_OUTPUTS = 32 };

static const FcShape shapes[] = {
  {1, 64, 16, 0, -2, 0x13198a2eu},
  {2, 31, 7, 3, 1, 0x243f6a88u},
  {1, 128, 32, -5, 0, 0xa4093822u},
};
#define CASES TFLM_COUNT(shapes)

typedef struct {
  int8_t x[MAX_BATCH * MAX_INPUTS], w[MAX_INPUTS * MAX_OUTPUTS];
  int32_t bias[MAX_OUTPUTS];
  int shift[MAX_OUTPUTS];
} FcInputs;

static int valid_shape(const FcShape *s) {
  return s->batches > 0 && s->batches <= MAX_BATCH &&
         s->inputs > 0 && s->inputs <= MAX_INPUTS &&
         s->outputs > 0 && s->outputs <= MAX_OUTPUTS &&
         s->input_offset >= -127 && s->input_offset <= 128 &&
         s->output_offset >= -128 && s->output_offset <= 127;
}

static void generate(const FcShape *s, FcInputs *a) {
  uint32_t rng = s->seed;
  for (int i = 0; i < s->batches * s->inputs; ++i)
    a->x[i] = tflm_i8(&rng);
  for (int i = 0; i < s->outputs * s->inputs; ++i)
    a->w[i] = (int)(tflm_rand(&rng) % 255) - 127;
  for (int i = 0; i < s->outputs; ++i) {
    a->bias[i] = (int)tflm_rand(&rng) - 32768;
    a->shift[i] = -7 - (int)(tflm_rand(&rng) % 4);
  }
}
