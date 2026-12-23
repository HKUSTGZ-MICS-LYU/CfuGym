/* TFLM INT8 FullyConnectedPerChannel, single rounding. One invocation
   processes the whole public shape/seed corpus; no timed generation/checks. */
#include "fc_cases.h"
#define LOCAL_SCALE_FACTOR 1

static FcInputs data[CASES];
static int8_t output[CASES][MAX_BATCH * MAX_OUTPUTS];

void initialise_benchmark(void) {
  for (unsigned i = 0; i < CASES; ++i) {
    if (!valid_shape(&shapes[i])) __builtin_trap();
    generate(&shapes[i], &data[i]);
  }
}

/* Q31 multiplier 2^30 per channel. Accumulation and rounding fit int32. */
static void fully_connected(const FcShape *s, const FcInputs *a, int8_t *out) {
  for (int b = 0; b < s->batches; ++b) {
    for (int c = 0; c < s->outputs; ++c) {
      int32_t acc = a->bias[c];
      for (int k = 0; k < s->inputs; ++k)
        acc += (a->x[b * s->inputs + k] + s->input_offset) * a->w[c * s->inputs + k];
      int bits = 1 - a->shift[c];
      int y = ((acc + (1 << (bits - 1))) >> bits) + s->output_offset;
      out[b * s->outputs + c] = y < -128 ? -128 : y > 127 ? 127 : y;
    }
  }
}

int benchmark(void) {
  for (unsigned i = 0; i < CASES; ++i)
    fully_connected(&shapes[i], &data[i], output[i]);
  return 0;
}

void warm_caches(int heat) {
  while (heat-- > 0) benchmark();
}

int verify_benchmark(int result) {
  if (result != 0) return 0;
  for (unsigned i = 0; i < CASES; ++i) {
    const FcShape *s = &shapes[i];
    static FcInputs fresh;
    generate(s, &fresh);
    for (int k = 0; k < s->batches * s->inputs; ++k)
      if (fresh.x[k] != data[i].x[k]) return 0;
    for (int k = 0; k < s->outputs * s->inputs; ++k)
      if (fresh.w[k] != data[i].w[k]) return 0;
    for (int j = 0; j < s->batches * s->outputs; ++j) {
      int c = j % s->outputs;
      int row = j / s->outputs;
      if (fresh.bias[c] != data[i].bias[c] || fresh.shift[c] != data[i].shift[c]) return 0;
      int64_t sum = fresh.bias[c];
      for (int k = 0; k < s->inputs; ++k)
        sum += fresh.w[c * s->inputs + k] * (fresh.x[row * s->inputs + k] + s->input_offset);
      int shift = 31 - fresh.shift[c];
      int64_t scaled = (sum * (1LL << 30) + (1LL << (shift - 1))) >> shift;
      scaled += s->output_offset;
      if (scaled > 127) scaled = 127;
      if (scaled < -128) scaled = -128;
      if (output[i][j] != scaled) return 0;
    }
  }
  return 1;
}
