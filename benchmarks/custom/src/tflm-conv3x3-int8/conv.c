/* TFLM ConvPerChannel, 3x3 OHWI filters, unit dilation. */
#include "conv_cases.h"
#define LOCAL_SCALE_FACTOR 1

static const ConvShape shapes[] = {
  {5, 7, 3, 5, 1, 1, 11, -7, 0x47031u},
  {7, 5, 4, 8, 2, 1, -9, 3, 0x83526u},
  {3, 4, 1, 3, 1, 0, 128, -21, 0x10203u},
};
static ConvInputs data[TFLM_COUNT(shapes)];
static int8_t output[TFLM_COUNT(shapes)][MAX_PIXELS * MAX_OUTPUTS];

void initialise_benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i)
    generate(&shapes[i], shapes[i].inputs, &data[i]);
}

static void conv3x3(const ConvShape *s, const ConvInputs *a, int8_t *out) {
  int oh = extent(s->height, s), ow = extent(s->width, s);
  for (int y = 0; y < oh; ++y) {
    for (int x = 0; x < ow; ++x) {
      for (int c = 0; c < s->outputs; ++c) {
        int32_t acc = a->bias[c];
        for (int ky = 0; ky < 3; ++ky) {
          int iy = y * s->stride + ky - s->pad;
          if (iy < 0 || iy >= s->height) continue;
          for (int kx = 0; kx < 3; ++kx) {
            int ix = x * s->stride + kx - s->pad;
            if (ix < 0 || ix >= s->width) continue;
            int pixel = (iy * s->width + ix) * s->inputs;
            int weight = (9 * c + 3 * ky + kx) * s->inputs;
            for (int k = 0; k < s->inputs; ++k)
              acc += (a->x[pixel + k] + s->input_offset) * a->w[weight + k];
          }
        }
        /* Q31 multiplier 2^30, single rounding; at most 36 products. */
        int bits = 1 - a->shift[c];
        *out++ = tflm_sat8(((acc + (1 << (bits - 1))) >> bits) + s->output_offset);
      }
    }
  }
}

int benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i)
    conv3x3(&shapes[i], &data[i], output[i]);
  return 0;
}

void warm_caches(int heat) {
  while (heat-- > 0) benchmark();
}

int verify_benchmark(int result) {
  if (result != 0) return 0;
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) {
    const ConvShape *s = &shapes[i];
    static ConvInputs fresh;
    generate(s, s->inputs, &fresh);
    for (int j = 0; j < s->height * s->width * s->inputs; ++j)
      if (fresh.x[j] != data[i].x[j]) return 0;
    for (int j = 0; j < 9 * s->inputs * s->outputs; ++j)
      if (fresh.w[j] != data[i].w[j]) return 0;
    int rows = 1 + (s->height - 3 + 2 * s->pad) / s->stride;
    int cols = 1 + (s->width - 3 + 2 * s->pad) / s->stride;
    for (int c = 0; c < s->outputs; ++c) {
      if (fresh.bias[c] != data[i].bias[c] || fresh.shift[c] != data[i].shift[c]) return 0;
      for (int j = 0; j < rows * cols; ++j) {
        int64_t sum = fresh.bias[c];
        for (int t = 0; t < 9; ++t) {
          int row = j / cols * s->stride - s->pad + t / 3;
          int col = j % cols * s->stride - s->pad + t % 3;
          if (row < 0 || col < 0 || row >= s->height || col >= s->width) continue;
          for (int k = 0; k < s->inputs; ++k) {
            int v = fresh.x[(row * s->width + col) * s->inputs + k];
            sum += fresh.w[(c * 9 + t) * s->inputs + k] * (v + s->input_offset);
          }
        }
        int shift = 31 - fresh.shift[c];
        int64_t q = ((sum * (1LL << 30) + (1LL << (shift - 1))) >> shift) + s->output_offset;
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        if (output[i][j * s->outputs + c] != q) return 0;
      }
    }
  }
  return 1;
}
