# LayerNorm-FP16-dev development contract

FP32 centered population variance, epsilon 1e-5, FP16 gamma and beta. Beta convention is a development choice.

Forward only with finite contiguous FP16 inputs on one device. Bounded development inputs in [-1,1]. Separate input and output buffers. Tolerances are provisional development gates.
