/* TFLM MaxPool: single-batch NHWC, square windows, VALID or SAME. */
#include "tflm_cases.h"
#define LOCAL_SCALE_FACTOR 1

typedef struct {
  int h, w, channels, filter, stride, pad, oh, ow, low, high;
  uint32_t seed;
} PoolCase;

static const PoolCase cases[] = {
    {12, 12, 8, 2, 2, 0, 6, 6, -128, 127, 97},
    {9, 7, 5, 3, 2, 1, 5, 4, -128, 91, 239},
    {1, 13, 3, 3, 1, 1, 1, 13, 0, 127, 613},
};
static int8_t input[TFLM_COUNT(cases)][12 * 12 * 8];
static int8_t output[TFLM_COUNT(cases)][6 * 6 * 8];

void initialise_benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    const PoolCase *s = &cases[i];
    uint32_t state = s->seed;
    for (int j = 0; j < s->h * s->w * s->channels; ++j)
      input[i][j] = tflm_i8(&state);
  }
}

static void maxpool_int8(const PoolCase *s, const int8_t *in, int8_t *out) {
  for (int y = 0; y < s->oh; ++y) {
    int top = y * s->stride - s->pad;
    for (int x = 0; x < s->ow; ++x) {
      int left = x * s->stride - s->pad;
      for (int c = 0; c < s->channels; ++c) {
        int best = s->low;
        for (int r = top < 0 ? 0 : top; r < top + s->filter && r < s->h; ++r)
          for (int k = left < 0 ? 0 : left; k < left + s->filter && k < s->w; ++k) {
            int v = in[(r * s->w + k) * s->channels + c];
            if (v > best) best = v;
          }
        *out++ = best > s->high ? s->high : best;
      }
    }
  }
}

int benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i)
    maxpool_int8(&cases[i], input[i], output[i]);
  return 0;
}

void warm_caches(int heat) {
  while (heat-- > 0) benchmark();
}

int verify_benchmark(int result) {
  if (result != 0) return 0;
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    const PoolCase *s = &cases[i];
    uint32_t state = s->seed;
    int8_t expected[sizeof output[0]];
    int n = s->oh * s->ow * s->channels;
    for (int j = 0; j < n; ++j) expected[j] = -128;
    /* Scatter each original pixel into every covering output window. */
    for (int y = 0; y < s->h; ++y)
      for (int x = 0; x < s->w; ++x)
        for (int c = 0; c < s->channels; ++c) {
          int v = tflm_i8(&state);
          if (input[i][(y * s->w + x) * s->channels + c] != v) return 0;
          for (int r = (y + s->pad) / s->stride; r >= 0 && r * s->stride > y + s->pad - s->filter; --r)
            for (int k = (x + s->pad) / s->stride; k >= 0 && k * s->stride > x + s->pad - s->filter; --k) {
              if (r >= s->oh || k >= s->ow) continue;
              int j = (r * s->ow + k) * s->channels + c;
              if (expected[j] < v) expected[j] = v;
            }
        }
    for (int j = 0; j < n; ++j) {
      int v = expected[j];
      if (v < s->low) v = s->low;
      if (v > s->high) v = s->high;
      if (v != output[i][j]) return 0;
    }
  }
  return 1;
}
