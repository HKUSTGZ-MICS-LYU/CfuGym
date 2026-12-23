#ifndef CFUBENCH_W4_CASES_H
#define CFUBENCH_W4_CASES_H
#include "tflm_cases.h"

enum { MAX_BATCH = 3, MAX_INPUTS = 128, MAX_OUTPUTS = 32 };
typedef struct {
  int batches, inputs, outputs, input_offset, output_offset, bits;
  uint32_t seed;
} W4Shape;

static const W4Shape shapes[] = {
    {1, 17, 9, -7, 4, 4, 0x1a3465u},
    {3, 63, 24, 19, -8, 6, 0xe71432u},
    {2, 128, 32, 0, 1, 6, 0x9319acu},
};

typedef struct {
  int8_t x[MAX_BATCH * MAX_INPUTS];
  uint8_t packed[(MAX_INPUTS * MAX_OUTPUTS + 1) / 2];
  int32_t bias[MAX_OUTPUTS];
} W4Inputs;

static void generate(const W4Shape *s, W4Inputs *a) {
  uint32_t rng = s->seed;
  for (int i = 0; i < s->batches * s->inputs; ++i) a->x[i] = tflm_i8(&rng);
  /* Dense packing spans rows. An odd final element leaves a random high pad. */
  for (int i = 0; i < (s->outputs * s->inputs + 1) / 2; ++i)
    a->packed[i] = tflm_rand(&rng) & 255u;
  for (int i = 0; i < s->outputs; ++i)
    a->bias[i] = (int)(tflm_rand(&rng) % 2048u) - 1024;
}
#endif
