// Public, deterministic INT8 fixtures for the upstream TFLM reference kernels.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>

#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/depthwise_conv.h"
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/fully_connected.h"

// Keep test access to the actual workload buffers local to this host TU.
namespace target_fc {
#include "../../custom/src/tflm-fc-int8/fc.c"
}

using namespace tflite::micro;

template <int N>
static RuntimeShape shape(const int32_t (&dims)[N]) {
  return RuntimeShape(N, dims);
}

template <int N>
static void emit(const int8_t (&output)[N]) {
  for (int value : output) std::printf("%d\n", value);
}

static bool check_fc(const target_fc::FcShape& s, const target_fc::FcInputs& a,
                     const int8_t* actual) {
  FullyConnectedParams p{};
  p.input_offset = s.input_offset;
  p.output_offset = s.output_offset;
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  int32_t mult[target_fc::MAX_OUTPUTS];
  std::fill_n(mult, s.outputs, 1 << 30);
  int8_t expected[target_fc::MAX_BATCH * target_fc::MAX_OUTPUTS]{};
  reference_integer_ops::FullyConnectedPerChannel(
      p, mult, a.shift, shape({s.batches, s.inputs}), a.x,
      shape({s.outputs, s.inputs}), a.w, shape({s.outputs}), a.bias,
      shape({s.batches, s.outputs}), expected);
  if (std::memcmp(expected, actual, s.batches * s.outputs) == 0) return true;
  std::fprintf(stderr, "FC mismatch B=%d K=%d N=%d seed=%u\n",
               s.batches, s.inputs, s.outputs, s.seed);
  return false;
}

static bool fc_corpus() {
  namespace f = target_fc;
  f::initialise_benchmark();
  if (!f::verify_benchmark(f::benchmark())) return false;
  for (unsigned i = 0; i < std::size(f::shapes); ++i) {
    if (!check_fc(f::shapes[i], f::data[i], f::output[i])) return false;
  }
  // Extra deterministic shape sweep, never included in timed target work.
  uint32_t state = 0xb7e15162u;
  for (int i = 0; i < 32; ++i) {
    auto draw = [&](int n) { return int(f::tflm_rand(&state) % n); };
    f::FcShape s{1 + draw(f::MAX_BATCH), 1 + draw(f::MAX_INPUTS),
                 1 + draw(f::MAX_OUTPUTS), draw(256) - 127, draw(256) - 128, state};
    f::FcInputs a{};
    int8_t actual[f::MAX_BATCH * f::MAX_OUTPUTS]{};
    f::generate(&s, &a);
    f::fully_connected(&s, &a, actual);
    if (!check_fc(s, a, actual)) return false;
  }
  return true;
}

static void fc() {
  FullyConnectedParams p{};
  p.input_offset = 1;
  p.output_offset = -2;
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  const int8_t x[] = {-3, 4, 1, 0, 8, 2, -1, 3, 5, -7};
  const int8_t w[] = {2, -1, 3, 0, 1, 1, 1, 1, 1, 1, 50, 0, 0, 0, -50};
  const int32_t bias[] = {1, -3, 5};
  const int32_t mult[] = {1 << 30, 1 << 30, 1 << 30};
  const int shift[] = {0, 0, 0};
  int8_t out[6]{};
  reference_integer_ops::FullyConnectedPerChannel(
      p, mult, shift, shape({2, 5}), x, shape({3, 5}), w, shape({3}), bias,
      shape({2, 3}), out);
  emit(out);
}

static void depthwise() {
  DepthwiseParams p{};
  p.stride_width = p.stride_height = 1;
  p.dilation_width_factor = p.dilation_height_factor = 1;
  p.padding_values.width = p.padding_values.height = 1;
  p.depth_multiplier = 1;
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  const int8_t x[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  const int8_t w[] = {1, 0, -1, 2, 0, -2, 1, 0, -1};
  const int32_t bias[] = {1}, mult[] = {1 << 30}, shift[] = {0};
  const auto dims = shape({1, 3, 3, 1});
  int8_t out[9]{};
  reference_integer_ops::DepthwiseConvPerChannel(
      p, mult, shift, dims, x, dims, w, shape({1}), bias, dims, out);
  emit(out);
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  if (std::strcmp(argv[1], "tflm-fc-int8") == 0) {
    if (!fc_corpus()) return 1;
    fc();
  }
  else if (std::strcmp(argv[1], "tflm-dwconv3x3-int8") == 0) depthwise();
  else return 2;
  return 0;
}
