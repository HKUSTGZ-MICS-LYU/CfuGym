/* Scalar C adaptation of TFLM internal/fixedpoint.h (gemmlowp).
 * Copyright 2026 The TensorFlow Authors. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     https://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef CFUBENCH_ACTIVATION_MATH_H
#define CFUBENCH_ACTIVATION_MATH_H
#include <stdint.h>

/* Rounding high multiply; neither operand pair can be (INT_MIN, INT_MIN). */
static inline int32_t mul_q31(int32_t a, int32_t b) {
  return (int32_t)(((int64_t)a * b + (1 << 30)) >> 31);
}

/* exp(-n/32), 0 <= n <= 496. All scales used by the two tasks have an
   exact representation in these units. Reduce to [-1/4, 0), then restore
   the remaining binary powers in the same order as exp_on_negative_values. */
static inline int32_t exp_neg_q31(int n) {
  static const int32_t factors[] = {
    1672461947, 1302514674, 790015084, 290630308, 39332535, 720401
  };
  if (!n) return INT32_MAX;
  int32_t x = (3 - ((n - 1) & 7)) * (1 << 26);
  int32_t x2 = mul_q31(x, x);
  int32_t x3 = mul_q31(x2, x);
  int32_t x4 = mul_q31(x2, x2);
  int32_t tail = (mul_q31(((x4 + 2) >> 2) + x3, 715827883) + x2 + 1) >> 1;
  int32_t y = 1895147668 + mul_q31(1895147668, x + tail);
  for (int bits = (n - 1) >> 3, i = 0; bits; bits >>= 1, ++i)
    if (bits & 1) y = mul_q31(y, factors[i]);
  return y;
}

/* 1/(1+a) in Q0.31: refine the reciprocal of the half denominator in
   Q2.29, then fold the factor of two into the final rescaling. */
static inline int32_t reciprocal_q31(int32_t a) {
  int32_t half = ((uint32_t)a + (1u << 31)) >> 1;
  int32_t x = 1515870810 + mul_q31(half, -1010580540);
  for (int i = 0; i < 3; ++i)
    x += 4 * mul_q31(x, (1 << 29) - mul_q31(half, x));
  return x >= (1 << 30) ? INT32_MAX : 2 * x;
}
#endif
