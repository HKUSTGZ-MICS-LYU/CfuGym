#ifndef CFUBENCH_BMM_REFERENCE_H
#define CFUBENCH_BMM_REFERENCE_H

#include <cstdio>
#include <vector>
#include "tensorflow/lite/micro/kernels/internal/reference/batch_matmul.h"

// Mirror TFLM BatchMatMulEval: RHS rows first, LHS data with swapped dims
// second. Caller provides RHS transposed in memory (already true for K).
static bool check_bmm(int heads, int rows, int cols, int depth,
                      const int8_t* lhs, const int8_t* rhs_t, const int8_t* actual,
                      int lhs_offset, int rhs_offset, int output_offset,
                      int multiplier, int shift) {
  using namespace tflite::micro;
  FullyConnectedParams p{};
  p.input_offset = lhs_offset;
  p.weights_offset = rhs_offset;
  p.output_offset = output_offset;
  p.output_multiplier = multiplier;
  p.output_shift = shift;
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  const int32_t r[] = {heads, cols, depth};
  const int32_t l[] = {heads, depth, rows};
  const int32_t o[] = {heads, rows, cols};
  std::vector<int8_t> expected(heads * rows * cols);
  reference_ops::BatchMatMul<int8_t, int32_t>(
      p, RuntimeShape(3, r), rhs_t, RuntimeShape(3, l), lhs,
      RuntimeShape(3, o), expected.data());
  for (size_t j = 0; j < expected.size(); ++j) {
    if (actual[j] != expected[j]) {
      std::fprintf(stderr, "BMM H=%d M=%d N=%d K=%d [%zu]: got %d, expected %d\n",
                   heads, rows, cols, depth, j, actual[j], expected[j]);
      return false;
    }
  }
  return true;
}

#endif
