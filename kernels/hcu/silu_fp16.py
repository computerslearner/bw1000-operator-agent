"""Tail-safe SiLU kernel for extension integration."""
import ctypes as C
import os
from pathlib import Path
import torch
import tilelang
import tilelang.language as T


_NATIVE_LIB = None


def _native_silu():
    value = os.environ.get("HLK_ELEMENTWISE_REDUCE_LIBRARY")
    if not value:
        return None
    path = Path(value)
    if not path.is_file():
        return None
    global _NATIVE_LIB
    if _NATIVE_LIB is None:
        _NATIVE_LIB = C.CDLL(str(path))
    function = getattr(_NATIVE_LIB, "silu_fp16", None)
    if function is None:
        return None
    function.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p]
    function.restype = C.c_int
    return function


def build(n, *, block=256, threads=128):
    if any(type(v) is not int or v <= 0 for v in (n, block, threads)) or threads > 1024:
        raise ValueError("invalid SiLU build dimensions")

    native = _native_silu()
    if native is not None:
        stream_handle = torch.cuda.current_stream().cuda_stream
        def call(x, y):
            status = native(x.data_ptr(), y.data_ptr(), n,
                            stream_handle)
            if status:
                raise RuntimeError(f"native SiLU kernel failed with status {status}")
        call.get_kernel_source = lambda: "native HIP silu_fp16"
        return call

    @T.prim_func
    def main(X: T.Tensor((n,), "float16"), Y: T.Tensor((n,), "float16")):
        with T.Kernel(T.ceildiv(n, block), threads=threads) as bx:
            for i in T.Parallel(block):
                index = bx * block + i
                if index < n:
                    value = T.Cast("float32", X[index])
                    Y[index] = T.Cast("float16", value / (T.float32(1) + T.exp(-value)))

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind":"hcu", "mcpu":arch})