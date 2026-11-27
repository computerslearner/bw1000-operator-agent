# Softmax-FP16 development contract

stable last-axis max subtraction, exp and normalization in FP32; FP16 output

Forward only with finite contiguous FP16 inputs on one device. Bounded development inputs in [-1,1]. Separate input and output buffers. Tolerances are provisional development gates.
