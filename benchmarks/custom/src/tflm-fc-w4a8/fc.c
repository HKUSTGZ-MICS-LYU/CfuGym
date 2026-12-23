/* TFLM kTfLiteInt4 filter path: unpack once per invocation, not per batch. */
#include "w4_cases.h"
#define LOCAL_SCALE_FACTOR 1

static W4Inputs inputs[TFLM_COUNT(shapes)];
static int8_t output[TFLM_COUNT(shapes)][MAX_BATCH * MAX_OUTPUTS];

void initialise_benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i)
    generate(&shapes[i], &inputs[i]);
}

static void fully_connected_w4a8(const W4Shape *s, const W4Inputs *a, int8_t *out) {
  static int8_t weights[MAX_INPUTS * MAX_OUTPUTS];
  int n = s->outputs * s->inputs;
  for (int i = 0; i < n / 2; ++i) {
    int byte = a->packed[i];
    weights[2 * i] = ((byte & 15) ^ 8) - 8;
    weights[2 * i + 1] = ((byte >> 4) ^ 8) - 8;
  }
  if (n & 1) weights[n - 1] = ((a->packed[n / 2] & 15) ^ 8) - 8;

  for (int b = 0; b < s->batches; ++b) {
    for (int c = 0; c < s->outputs; ++c) {
      int32_t sum = a->bias[c];
      for (int k = 0; k < s->inputs; ++k)
        sum += (a->x[b * s->inputs + k] + s->input_offset) * weights[c * s->inputs + k];
      int y = (sum + (1 << (s->bits - 1))) >> s->bits;
      out[b * s->outputs + c] = tflm_sat8(y + s->output_offset);
    }
  }
}

int benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i)
    fully_connected_w4a8(&shapes[i], &inputs[i], output[i]);
  return 0;
}

void warm_caches(int heat) {
  while (heat-- > 0) benchmark();
}

int verify_benchmark(int result) {
  if (result != 0) return 0;
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) {
    const W4Shape *s = &shapes[i];
    static W4Inputs fresh;
    generate(s, &fresh);
    for (int j = 0; j < s->batches * s->inputs; ++j)
      if (inputs[i].x[j] != fresh.x[j]) return 0;
    for (int j = 0; j < (s->outputs * s->inputs + 1) / 2; ++j)
      if (inputs[i].packed[j] != fresh.packed[j]) return 0;
    for (int c = 0; c < s->outputs; ++c) {
      if (inputs[i].bias[c] != fresh.bias[c]) return 0;
      for (int b = 0; b < s->batches; ++b) {
        int64_t acc = fresh.bias[c];
        for (int k = 0; k < s->inputs; ++k) {
          int index = c * s->inputs + k;
          int w = (fresh.packed[index / 2] >> (4 * (index % 2))) & 15;
          if (w >= 8) w -= 16;
          acc += w * (fresh.x[b * s->inputs + k] + s->input_offset);
        }
        int shift = 30 + s->bits;
        int64_t y = ((acc * (1LL << 30) + (1LL << (shift - 1))) >> shift) + s->output_offset;
        if (output[i][b * s->outputs + c] != (y < -128 ? -128 : y > 127 ? 127 : y)) return 0;
      }
    }
  }
  return 1;
}
