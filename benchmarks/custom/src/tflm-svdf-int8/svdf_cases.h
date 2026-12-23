#ifndef CFUBENCH_SVDF_CASES_H
#define CFUBENCH_SVDF_CASES_H
#include "tflm_cases.h"

enum { MAX_STEPS = 11, MAX_BATCH = 2, MAX_INPUTS = 32, MAX_FILTERS = 24,
       MAX_MEMORY = 8, MAX_UNITS = 12 };
typedef struct {
  int steps, batches, inputs, units, rank, memory, input_zp, output_zp;
  uint32_t seed;
} SvdfShape;

static const SvdfShape shapes[] = {
    {4, 1, 13, 7, 1, 5, -13, 5, 0x71cb23u},
    {11, 2, 32, 12, 2, 8, 0, -8, 0x82f71au},
    {7, 2, 19, 5, 3, 3, 9, 2, 0x1ca429u},
};

typedef struct {
  int8_t x[MAX_STEPS * MAX_BATCH * MAX_INPUTS];
  int8_t feature[MAX_FILTERS * MAX_INPUTS];
  int8_t time[MAX_FILTERS * MAX_MEMORY];
  int32_t bias[MAX_UNITS];
} SvdfInputs;

static void generate(const SvdfShape *s, SvdfInputs *a) {
  uint32_t rng = s->seed;
  int filters = s->units * s->rank;
  for (int i = 0; i < s->steps * s->batches * s->inputs; ++i) a->x[i] = tflm_i8(&rng);
  for (int i = 0; i < filters * s->inputs; ++i) a->feature[i] = tflm_i8(&rng);
  for (int i = 0; i < filters * s->memory; ++i) a->time[i] = tflm_i8(&rng);
  for (int i = 0; i < s->units; ++i) a->bias[i] = (int)(tflm_rand(&rng) % 8192u) - 4096;
}
#endif
