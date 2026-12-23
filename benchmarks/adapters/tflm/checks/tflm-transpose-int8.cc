#include <cstdio>
#include "tensorflow/lite/micro/kernels/internal/reference/transpose.h"
#include "../../../custom/src/tflm-transpose-int8/transpose.c"

int main() {
  using namespace tflite::micro;
  initialise_benchmark();
  int result = benchmark();
  for (unsigned i = 0; i < TFLM_COUNT(cases); ++i) {
    const auto& s = cases[i];
    TransposeParams p{};
    p.perm_count = 4;
    int32_t out[4];
    for (int k = 0; k < 4; ++k) {
      p.perm[k] = s.perm[k];
      out[k] = s.dims[p.perm[k]];
    }
    int8_t ref[sizeof output[0]]{};
    RuntimeShape shape(4, s.dims);
    reference_ops::Transpose(p, shape, input[i], RuntimeShape(4, out), ref);
    for (int j = 0; j < shape.FlatSize(); ++j)
      if (ref[j] != output[i][j]) {
        std::fprintf(stderr, "Transpose seed=%u index=%d expected=%d got=%d\n",
                     s.seed, j, ref[j], output[i][j]);
        return 1;
      }
  }
  if (verify_benchmark(result)) return 0;
  std::fprintf(stderr, "Transpose target verification failed\n");
  return 1;
}
