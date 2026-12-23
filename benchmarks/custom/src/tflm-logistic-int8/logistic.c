/* TFLM INT8 Logistic: input scale 2^-fraction, output scale 1/256, zp -128. */
#include "logistic_cases.h"
#include "activation_math.h"
#define LOCAL_SCALE_FACTOR 1

static int8_t input[TFLM_COUNT(cases)][MAX_SIZE], output[TFLM_COUNT(cases)][MAX_SIZE];

void initialise_benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) generate(&cases[i], input[i]);
}

static void logistic_int8(const LogisticCase *s, const int8_t *in, int8_t *out) {
  int radius = 15 << (s->fraction - 1);  /* CalculateInputRadius(4, 28-fraction) */
  for (int j = 0; j < s->size; ++j) {
    int x = in[j] - s->zero;
    if (x <= -radius) out[j] = -128;
    else if (x >= radius) out[j] = 127;
    else if (!x) out[j] = 0;
    else {
      int n = (x < 0 ? -x : x) << (5 - s->fraction);
      int32_t y = reciprocal_q31(exp_neg_q31(n));
      if (x < 0) y = INT32_MAX - y;
      out[j] = tflm_sat8((int32_t)(((uint32_t)y + (1 << 22)) >> 23) - 128);
    }
  }
}

int benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i)
    logistic_int8(&cases[i], input[i], output[i]);
  return 0;
}

void warm_caches(int heat) {
  while (heat-- > 0) benchmark();
}

int verify_benchmark(int result) {
  if (result) return 0;
  /* Pinned integer Logistic outputs, independently checked on host. */
  static const int8_t expected[TFLM_COUNT(cases)][MAX_SIZE] = {
    {
      -128, 127, 0, -128, 127, 127, 127, -128, -86, 127, 127, 127,
      127, 127, -127, 104, -128,
    },
    {
      -128, 127, 0, -128, 127, -113, -109, 113, -128, 113, 106, -74,
      -35, 111, 115, -128, -122, 117, 127, -76, 120, -39, -76, -127,
      127, 74, 115, 120, -76, -88, -128, -128, 113, -128, -127, -128,
      114, 127, -35, 121, -114, 125, 112, -126, 107, -84, 127, -71,
      -121, 127, 113, 42, 127, -109, 120, -123, 107, -59, 127, 49,
      -104, -127, -125, 110,
    },
    {
      -125, 121, 0, -125, 121, -125, 110, 22, 80, 117, -116, -110,
      109, -104, 114, -121, 94, -118, -124, 41, -122, 85, 75, -125,
      -12, -12, 112, -41, -62, 37, -111, 117, -125, 26, -112, 97,
      -87, -74, 24, -125, -113, -42, 121, -75, -56, -85, 96, -109,
      -58, -101, -104, -117, 114, -115, -124, -118, 116, 101, 4, 103,
      -119, -87, -107, -116, -95, 113, -64, -111, -120, 49, 80, -111,
      -121, 117, 113, 115, 121, 81, -37, -117, -113, -67, -122, 70,
      4, 10, 86, -98, -71, -75, 12, -124, 81, 117, 24, 112,
      110, -125, 120, 22, -122, 119, -92, 54, 72, -125, -67, 89,
      -90, 18, 121, -101, -79, -117, -125, -119, 99, -122, 118, 110,
      -112, 109, -44, 120, -125, 10, -99, -20, 120,
    },
  };
  int8_t fresh[MAX_SIZE];
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    generate(&cases[i], fresh);
    for (int j = 0; j < cases[i].size; ++j)
      if (input[i][j] != fresh[j] || output[i][j] != expected[i][j]) return 0;
  }
  return 1;
}
