/* TFLM EvalInt8SvdfReference: int8 feature/time weights and state, state
   zero point 0, single-rounding scales 1/512 (feature) and 1/256 (time). */
#include "svdf_cases.h"
#define LOCAL_SCALE_FACTOR 1

static SvdfInputs inputs[TFLM_COUNT(shapes)];
static int8_t state[TFLM_COUNT(shapes)][MAX_BATCH * MAX_FILTERS * MAX_MEMORY];
static int8_t output[TFLM_COUNT(shapes)][MAX_STEPS * MAX_BATCH * MAX_UNITS];

void initialise_benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i)
    generate(&shapes[i], &inputs[i]);
}

static void svdf_step(const SvdfShape *s, const SvdfInputs *a, const int8_t *x,
                      int8_t *history, int8_t *out) {
  int filters = s->units * s->rank;
  for (int b = 0; b < s->batches; ++b) {
    for (int u = 0; u < s->units; ++u) {
      int32_t acc = a->bias[u];
      for (int r = 0; r < s->rank; ++r) {
        int f = u * s->rank + r;
        int8_t *row = history + (b * filters + f) * s->memory;
        for (int j = 1; j < s->memory; ++j) row[j - 1] = row[j];
        int32_t dot = 0;
        for (int k = 0; k < s->inputs; ++k)
          dot += a->feature[f * s->inputs + k] * (x[b * s->inputs + k] - s->input_zp);
        row[s->memory - 1] = tflm_sat8((dot + 256) >> 9);
        for (int j = 0; j < s->memory; ++j)
          acc += row[j] * a->time[f * s->memory + j];
      }
      out[b * s->units + u] = tflm_sat8(((acc + 128) >> 8) + s->output_zp);
    }
  }
}

int benchmark(void) {
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) {
    const SvdfShape *s = &shapes[i];
    /* Reset only at the sequence boundary, including after cache warmup. */
    for (int j = 0; j < s->batches * s->units * s->rank * s->memory; ++j)
      state[i][j] = 0;
    for (int t = 0; t < s->steps; ++t)
      svdf_step(s, &inputs[i], inputs[i].x + t * s->batches * s->inputs,
                state[i], output[i] + t * s->batches * s->units);
  }
  return 0;
}

void warm_caches(int heat) {
  while (heat-- > 0) benchmark();
}

int verify_benchmark(int result) {
  if (result != 0) return 0;
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) {
    const SvdfShape *s = &shapes[i];
    int filters = s->units * s->rank;
    static SvdfInputs fresh;
    generate(s, &fresh);
    for (int j = 0; j < s->steps * s->batches * s->inputs; ++j)
      if (inputs[i].x[j] != fresh.x[j]) return 0;
    for (int j = 0; j < filters * s->inputs; ++j)
      if (inputs[i].feature[j] != fresh.feature[j]) return 0;
    for (int j = 0; j < filters * s->memory; ++j)
      if (inputs[i].time[j] != fresh.time[j]) return 0;
    for (int j = 0; j < s->units; ++j)
      if (inputs[i].bias[j] != fresh.bias[j]) return 0;

    /* Independent non-recurrent oracle: project the full sequence, then
       evaluate causal windows using absolute timestamps and zero padding. */
    for (int b = 0; b < s->batches; ++b) {
      int8_t projected[MAX_FILTERS][MAX_STEPS];
      for (int f = 0; f < filters; ++f) {
        for (int t = 0; t < s->steps; ++t) {
          int64_t sum = 0;
          for (int k = 0; k < s->inputs; ++k)
            sum += (fresh.x[(t * s->batches + b) * s->inputs + k] - s->input_zp) *
                   fresh.feature[f * s->inputs + k];
          int64_t v = (sum * (1LL << 30) + (1LL << 38)) >> 39;
          projected[f][t] = v < -128 ? -128 : v > 127 ? 127 : v;
        }
        for (int j = 0; j < s->memory; ++j) {
          int t = s->steps - s->memory + j;
          if (state[i][(b * filters + f) * s->memory + j] !=
              (t < 0 ? 0 : projected[f][t])) return 0;
        }
      }
      for (int t = 0; t < s->steps; ++t) {
        for (int u = 0; u < s->units; ++u) {
          int64_t sum = fresh.bias[u];
          for (int lag = 0; lag < s->memory && lag <= t; ++lag)
            for (int f = u * s->rank; f < (u + 1) * s->rank; ++f)
              sum += projected[f][t - lag] * fresh.time[(f + 1) * s->memory - 1 - lag];
          int64_t y = ((sum * (1LL << 30) + (1LL << 37)) >> 38) + s->output_zp;
          if (output[i][(t * s->batches + b) * s->units + u] !=
              (y < -128 ? -128 : y > 127 ? 127 : y)) return 0;
        }
      }
    }
  }
  return 1;
}
