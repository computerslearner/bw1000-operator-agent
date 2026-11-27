# ResidualRMSNorm-FP16 development contract

U is float16 after addition; FP32 RMS with epsilon 1e-5 and gamma, rounded FP16 output.

Forward only with finite contiguous FP16 inputs on one device. Bounded development inputs in [-1,1]. Separate input and output buffers. Tolerances are provisional development gates.
