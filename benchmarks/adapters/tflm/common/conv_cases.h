#ifndef CFUBENCH_CONV_CASES_H
#define CFUBENCH_CONV_CASES_H

#include "tflm_cases.h"

/* NHWC, batch 1. Padding is symmetric; stride 2 uses odd spatial sizes. */
typedef struct {
  int height, width, inputs, outputs, stride, pad;
  int input_offset, output_offset;
  uint32_t seed;
} ConvShape;

enum { MAX_PIXELS = 7 * 7, MAX_INPUTS = 4, MAX_OUTPUTS = 8 };
typedef struct {
  int8_t x[MAX_PIXELS * MAX_INPUTS];
  int8_t w[9 * MAX_INPUTS * MAX_OUTPUTS];
  int32_t bias[MAX_OUTPUTS], shift[MAX_OUTPUTS];
} ConvInputs;

static int extent(int size, const ConvShape *s) {
  return (size + 2 * s->pad - 3) / s->stride + 1;
}

/* Filter depth is Cin for OHWI convolution and 1 for depthwise 1HWO. */
static void generate(const ConvShape *s, int filter_depth, ConvInputs *a) {
  uint32_t state = s->seed;
  for (int k = 0; k < s->height * s->width * s->inputs; ++k)
    a->x[k] = tflm_i8(&state);
  for (int k = 0; k < 9 * filter_depth * s->outputs; ++k)
    a->w[k] = (int)(tflm_rand(&state) % 255u) - 127;
  for (int c = 0; c < s->outputs; ++c) {
    a->bias[c] = (int)tflm_rand(&state) - 32768;
    a->shift[c] = -7 - (c % 3);
  }
}

#endif
