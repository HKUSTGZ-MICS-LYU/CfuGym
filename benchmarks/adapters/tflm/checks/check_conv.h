// Include after the workload and upstream kernel to compare their actual buffers.
#include <cstdio>

using namespace tflite::micro;

template <int N>
static RuntimeShape shape(const int32_t (&dims)[N]) {
  return RuntimeShape(N, dims);
}

template <typename Params, typename Kernel>
static bool compare(const ConvShape& s, const ConvInputs& a, const int8_t* actual,
                    Params p, const RuntimeShape& filter, Kernel kernel) {
  p.input_offset = s.input_offset;
  p.output_offset = s.output_offset;
  p.stride_width = p.stride_height = s.stride;
  p.padding_values.width = p.padding_values.height = s.pad;
  p.dilation_width_factor = p.dilation_height_factor = 1;
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  int32_t mult[MAX_OUTPUTS];
  for (int c = 0; c < s.outputs; ++c) mult[c] = 1 << 30;
  int rows = (s.height + 2 * s.pad - 3) / s.stride + 1;
  int cols = (s.width + 2 * s.pad - 3) / s.stride + 1;
  int8_t expected[MAX_PIXELS * MAX_OUTPUTS]{};
  kernel(p, mult, a.shift, shape({1, s.height, s.width, s.inputs}), a.x,
         filter, a.w, shape({s.outputs}), a.bias,
         shape({1, rows, cols, s.outputs}), expected);
  for (int k = 0; k < rows * cols * s.outputs; ++k) {
    if (actual[k] != expected[k]) {
      std::fprintf(stderr, "seed=%u output[%d]: got %d, TFLM expected %d\n",
                   s.seed, k, actual[k], expected[k]);
      return false;
    }
  }
  return true;
}
