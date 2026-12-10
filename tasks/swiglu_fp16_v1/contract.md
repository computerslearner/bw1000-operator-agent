# SwiGLU gate product (FP16 development)
Two nonempty contiguous FP16 matrices gate[T,I] and up[T,I] on the same device,
finite and in [-8,8]. Shapes must match exactly. Broadcast inputs are invalid.
Compute SiLU(gate) and the product with up in FP32, with one FP16 rounding at
output. The caller owns the contiguous FP16 output [T,I]. Preserve both inputs
and all earlier outputs. The gate comes first. Forward only.
