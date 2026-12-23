"""Public replay corpus. Values are extra read-only headers, never host oracles."""

COMMON = 'benchmarks/adapters/tflm/common'
EXTRA_HEADERS = {
    'tflm-fc-int8': (),
    'tflm-fc-w4a8': (),
    'tflm-conv3x3-int8': ('conv_cases.h',),
    'tflm-dwconv3x3-int8': ('conv_cases.h',),
    'tflm-bmm-qk-int8': (),
    'tflm-bmm-av-int8': (),
    'tflm-softmax-int8': ('activation_math.h',),
    'tflm-rmsnorm-int8': (),
    'tflm-rope-int16': (),
    'tflm-add-int8': (),
    'tflm-logistic-int8': ('activation_math.h',),
    'tflm-maxpool-int8': (),
    'tflm-svdf-int8': (),
    'tflm-rfft-int16': (),
    'tflm-transpose-int8': (),
}
TASKS = tuple(EXTRA_HEADERS)
MINI = ('tflm-fc-w4a8', 'tflm-dwconv3x3-int8', 'tflm-bmm-qk-int8',
        'tflm-softmax-int8', 'tflm-rfft-int16')
