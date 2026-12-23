#include <cstdio>
#include <cstring>
#include "tensorflow/lite/micro/kernels/svdf_common.cc"
#include "../../../custom/src/tflm-svdf-int8/svdf.c"

// Only the scratch allocator is needed to call the pinned Eval kernel.
namespace tflite::micro {
void* MicroContextGetScratchBuffer(TfLiteContext* ctx, int index) {
  return static_cast<void**>(ctx->impl_)[index];
}
}  // namespace tflite::micro

int main() {
  using namespace tflite::micro;
  initialise_benchmark();
  warm_caches(2);
  if (!verify_benchmark(benchmark())) {
    std::fprintf(stderr, "SVDF target verification failed\n");
    return 1;
  }
  for (unsigned i = 0; i < TFLM_COUNT(shapes); ++i) {
    const auto& s = shapes[i];
    auto& a = inputs[i];
    int filters = s.units * s.rank;
    int n_state = s.batches * filters * s.memory;
    int n_out = s.batches * s.units;
    int32_t dots[MAX_BATCH * MAX_FILTERS], sums[MAX_BATCH * MAX_UNITS];
    void* scratch[] = {dots, sums};
    TfLiteContext ctx{};
    ctx.impl_ = scratch;
    OpDataSvdf op{};
    op.scratch_output_tensor_index = 1;
    op.input_zero_point = s.input_zp;
    op.output_zero_point = s.output_zp;
    op.effective_scale_1_a = op.effective_scale_2_a = 1 << 30;
    op.effective_scale_1_b = -8;
    op.effective_scale_2_b = -7;
    TfLiteSVDFParams params{};
    params.rank = s.rank;
    int8_t expected_state[MAX_BATCH * MAX_FILTERS * MAX_MEMORY]{};
    int8_t replay_state[MAX_BATCH * MAX_FILTERS * MAX_MEMORY]{};
    int8_t expected[MAX_BATCH * MAX_UNITS], replay[MAX_BATCH * MAX_UNITS];
    int xd[] = {2, s.batches, s.inputs}, fd[] = {2, filters, s.inputs};
    int td[] = {2, filters, s.memory}, bd[] = {1, s.units};
    int hd[] = {2, s.batches, filters * s.memory}, yd[] = {2, s.batches, s.units};
    auto tensor = [](int* dims, int8_t* ptr) {
      TfLiteEvalTensor t{};
      t.dims = reinterpret_cast<TfLiteIntArray*>(dims);
      t.type = kTfLiteInt8;
      t.data.int8 = ptr;
      return t;
    };
    auto feature = tensor(fd, a.feature), time = tensor(td, a.time);
    auto history = tensor(hd, expected_state), y = tensor(yd, expected);
    TfLiteEvalTensor bias{};
    bias.dims = reinterpret_cast<TfLiteIntArray*>(bd);
    bias.type = kTfLiteInt32;
    bias.data.i32 = a.bias;
    for (int t = 0; t < s.steps; ++t) {
      auto x = tensor(xd, a.x + t * s.batches * s.inputs);
      EvalInt8SvdfReference(&ctx, nullptr, &x, &feature, &time, &bias, &params,
                            &history, &y, op);
      svdf_step(&s, &a, x.data.int8, replay_state, replay);
      if (std::memcmp(expected_state, replay_state, n_state) ||
          std::memcmp(expected, replay, n_out) ||
          std::memcmp(expected, output[i] + t * n_out, n_out) ||
          (t == s.steps - 1 && std::memcmp(expected_state, state[i], n_state))) {
        std::fprintf(stderr, "SVDF mismatch case %u step %d seed=%u\n", i, t, s.seed);
        return 1;
      }
    }
  }
  return 0;
}
