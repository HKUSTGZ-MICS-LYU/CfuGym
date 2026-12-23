#ifndef CFUBENCH_TFLM_CASES_H
#define CFUBENCH_TFLM_CASES_H

#include <stdint.h>

#define TFLM_COUNT(a) (sizeof(a) / sizeof((a)[0]))

/* One independent stream per public case. Defined unsigned wraparound and
   high bits keep fixtures identical across native C, C++ and RV32. */
static inline uint32_t tflm_rand(uint32_t *state) {
  *state = *state * 1664525u + 1013904223u;
  return *state >> 16;
}

static inline int8_t tflm_i8(uint32_t *state) {
  return (int)(tflm_rand(state) % 256u) - 128;
}

static inline int8_t tflm_sat8(int32_t x) {
  return x < -128 ? -128 : x > 127 ? 127 : x;
}

#endif
