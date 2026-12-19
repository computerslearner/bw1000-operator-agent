"""FP16 Add+ReLU with explicit addition rounding."""
import ctypes as C
import os
from pathlib import Path
import torch
import tilelang
import tilelang.language as T


_ELEMENTWISE_LIB = None


def _native_add_relu():
    value = os.environ.get("HLK_ELEMENTWISE_LIBRARY")
    if not value or not Path(value).is_file():
        return None
    global _ELEMENTWISE_LIB
    if _ELEMENTWISE_LIB is None:
        _ELEMENTWISE_LIB = C.CDLL(value)
    function = getattr(_ELEMENTWISE_LIB, "add_relu_fp16", None)
    if function is None:
        return None
    function.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_void_p]
    function.restype = C.c_int
    return function


def build(n, *, block=256, threads=128):
    if any(type(v) is not int or v <= 0 for v in (n, block, threads)):
        raise ValueError("n, block, threads must be positive integers")
    if threads > 1024:
        raise ValueError("threads exceeds the recorded HCU target limit")

    native = _native_add_relu()
    if native is not None:
        stream_handle = torch.cuda.current_stream().cuda_stream
        def call(a, b, output):
            status = native(a.data_ptr(), b.data_ptr(), output.data_ptr(), n,
                            stream_handle)
            if status:
                raise RuntimeError(f"native AddReLU kernel failed with status {status}")
        call.get_kernel_source = lambda: "native HIP add_relu_fp16"
        return call

    @T.prim_func
    def main(A: T.Tensor((n,), "float16"),
             B: T.Tensor((n,), "float16"),
             C: T.Tensor((n,), "float16")):
        with T.Kernel(T.ceildiv(n, block), threads=threads) as bx:
            for i in T.Parallel(block):
                j = bx * block + i
                if j < n:
                    summed = T.Cast("float16", T.Cast("float32", A[j]) + T.Cast("float32", B[j]))
                    C[j] = T.Cast("float16", T.max(T.Cast("float32", summed), T.float32(0)))

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": arch})