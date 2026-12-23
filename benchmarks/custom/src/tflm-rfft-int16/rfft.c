/* Derived from the TFLM signal RFFT interface, not bit-exact KissFFT.
   The public transform is DFT(x)/N, bins 0..N/2, interleaved real/imag.
   Radix-2 DIT, Q30 roots and eight fractional guard bits; round rotations
   and final outputs to nearest (ties towards +infinity). */
#include "tflm_cases.h"
#define LOCAL_SCALE_FACTOR 1

enum { MAX_N = 64 };
static const struct {
  int length, log_n;
  uint32_t seed;
} cases[] = {{16, 4, 0x12345678u}, {25, 5, 0x31415926u}, {64, 6, 0xdeadbeefu}};
static int16_t input[TFLM_COUNT(cases)][MAX_N];
static int16_t output[TFLM_COUNT(cases)][MAX_N + 2];

void initialise_benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    uint32_t state = cases[i].seed;
    for (int j = 0; j < cases[i].length; ++j)
      input[i][j] = (int)tflm_rand(&state) - 32768;
  }
}

static int16_t quantize(int32_t value, int shift) {
  int32_t rounded = (value + (1 << (shift - 1))) >> shift;
  return rounded < -32768 ? -32768 : rounded > 32767 ? 32767 : rounded;
}

static void rfft_int16(const int16_t *x, int length, int log_n, int16_t *out) {
  /* round(2^30 sin(2 pi k / 64)), first quadrant. */
  static const int32_t sine[] = {
    0, 105245103, 209476638, 311690799, 410903207, 506158392, 596538995,
    681174602, 759250125, 830013654, 892783698, 946955747, 992008094,
    1027506862, 1053110176, 1068571464, 1073741824
  };
  /* N <= 64 gives magnitude <= 2^29 before rounding errors, so butterfly
     sums fit int32 and products fit int64 without stage scaling. */
  int32_t re[MAX_N], im[MAX_N];
  int n = 1 << log_n;
  for (int j = 0; j < n; ++j) {
    int rev = 0;
    for (int b = 0; b < log_n; ++b) rev = 2 * rev + ((j >> b) & 1);
    re[rev] = j < length ? x[j] * 256 : 0;
    im[rev] = 0;
  }
  for (int span = 2; span <= n; span *= 2) {
    for (int k = 0; k < span / 2; ++k) {
      int phase = k * (MAX_N / span);
      int64_t c = phase <= 16 ? sine[16 - phase] : -sine[phase - 16];
      int64_t s = phase <= 16 ? sine[phase] : sine[32 - phase];
      for (int a = k; a < n; a += span) {
        int b = a + span / 2;
        int32_t r = (c * re[b] + s * im[b] + (1 << 29)) >> 30;
        int32_t t = (c * im[b] - s * re[b] + (1 << 29)) >> 30;
        re[b] = re[a] - r;
        im[b] = im[a] - t;
        re[a] += r;
        im[a] += t;
      }
    }
  }
  for (int k = 0; k <= n / 2; ++k) {
    out[2 * k] = quantize(re[k], log_n + 8);
    out[2 * k + 1] = quantize(im[k], log_n + 8);
  }
}

int benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i)
    rfft_int16(input[i], cases[i].length, cases[i].log_n, output[i]);
  return 0;
}

void warm_caches(int heat) {
  while (heat-- > 0) benchmark();
}

int verify_benchmark(int result) {
  /* Rounded direct DFT, independently recomputed by the host check. */
  static const int16_t expected[][MAX_N + 2] = {
    {1027, 0, -3433, -5180, 3948, 6810, 2439, -1814, 21, -1301, -2858,
     -2519, -1286, -4126, 721, -1696, -2878, 0},
    {-275, 0, -1298, -3221, 205, 293, -1473, 2800, -4764, 790, 3479, 705,
     1242, 3375, 1437, 313, -284, -3458, 1613, 171, -3343, -1109, -568,
     2347, 227, -144, -739, 3021, 1279, -897, 2616, 2699, -270, 0},
    {-1815, 0, 1770, 4008, -81, 781, -939, -1244, -1187, -1764, -2252,
     329, 1266, 1556, -230, 921, 1499, 393, 2399, 789, 384, -45, -1120,
     -1760, 1269, -792, 72, -449, 1814, 109, 233, -1365, 1923, -502,
     265, -86, 1462, -1971, 528, 190, -2052, -2734, 164, -3620, -1042,
     3258, 2176, 1023, 219, 2595, -2021, 2009, -2253, 174, -532, -1947,
     -1338, -1319, -1322, -1766, -1122, -2068, -2069, -229, 590, 0}
  };
  if (result != 0) return 0;
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    uint32_t state = cases[i].seed;
    for (int j = 0; j < cases[i].length; ++j)
      if (input[i][j] != (int)tflm_rand(&state) - 32768) return 0;
    for (int j = 0; j < (1 << cases[i].log_n) + 2; ++j)
      if (output[i][j] != expected[i][j]) return 0;
  }
  return 1;
}
