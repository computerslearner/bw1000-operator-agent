# ReduceSum-FP16 development contract

Contiguous float16 matrix. Sum the last axis using float32 accumulation and return a float32 column matrix.

Forward only. Contiguous inputs on one device. Bounded finite development inputs in [-1, 1]. Original inputs and previous outputs must remain intact. Development tolerances below are provisional.
