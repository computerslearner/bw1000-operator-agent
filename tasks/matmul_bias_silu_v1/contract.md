# MatMulBiasSiLU-FP16 development contract

FP32 matrix accumulation, round C to FP16, add bias and round D to FP16, FP32 SiLU, FP16 output.

Forward only with finite contiguous FP16 inputs on one device. Bounded development inputs in [-1,1]. Separate input and output buffers. Tolerances are provisional development gates.
