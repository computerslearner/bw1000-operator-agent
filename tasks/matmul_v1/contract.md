# MatMul-FP16 development contract

contiguous A[M,K] and B[K,N], FP32 accumulation and FP16 output

Forward only with finite contiguous FP16 inputs on one device. Bounded development inputs in [-1,1]. Separate input and output buffers. Tolerances are provisional development gates.
