#pragma once
#include "tflm_cases.h"

typedef struct { int size, fraction, zero; uint32_t seed; } LogisticCase;
static const LogisticCase cases[] = {
  {17, 3, 0, 43}, {64, 4, -11, 59}, {129, 5, 13, 157}
};
enum { MAX_SIZE = 129 };

static void generate(const LogisticCase *s, int8_t *in) {
  uint32_t seed = s->seed;
  int radius = 15 << (s->fraction - 1);
  in[0] = -128;
  in[1] = 127;
  in[2] = s->zero;
  in[3] = tflm_sat8(s->zero - radius);
  in[4] = tflm_sat8(s->zero + radius);
  for (int j = 5; j < s->size; ++j) in[j] = tflm_i8(&seed);
}
