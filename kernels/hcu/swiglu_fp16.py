"""Registered evaluator baseline for the two-input gate contract."""
import ctypes as C
import os
from pathlib import Path
import torch
import tilelang
import tilelang.language as T


_ELEMENTWISE_LIB = None


def _native_swiglu():
    value = os.environ.get("HLK_ELEMENTWISE_LIBRARY")
    if not value or not Path(value).is_file():
        return None
    global _ELEMENTWISE_LIB
    if _ELEMENTWISE_LIB is None:
        _ELEMENTWISE_LIB = C.CDLL(value)
    function = getattr(_ELEMENTWISE_LIB, "swiglu_fp16", None)
    if function is None:
        return None
    function.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_void_p]
    function.restype = C.c_int
    return function


def build(t, width, *, block=256, threads=128):
    if any(type(v) is not int or v <= 0 for v in (t, width, block, threads)) or threads > 1024:
        raise ValueError("invalid SwiGLU geometry")

    native = _native_swiglu()
    if native is not None:
        stream_handle = torch.cuda.current_stream().cuda_stream
        def call(gate, up, output):
            status = native(gate.data_ptr(), up.data_ptr(), output.data_ptr(), t * width,
                            stream_handle)
            if status:
                raise RuntimeError(f"native SwiGLU kernel failed with status {status}")
        call.get_kernel_source = lambda: "native HIP swiglu_fp16"
        return call

    @T.prim_func
    def main(G: T.Tensor((t, width), "float16"), U: T.Tensor((t, width), "float16"),
             Y: T.Tensor((t, width), "float16")):
        with T.Kernel(T.ceildiv(width, block), t, threads=threads) as (bx, row):
            for lane in T.Parallel(block):
                col = bx * block + lane
                if col < width:
                    gate = T.Cast("float32", G[row, col])
                    silu = gate / (T.float32(1) + T.exp(-gate))
                    Y[row, col] = T.Cast("float16", silu * T.Cast("float32", U[row, col]))

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind":"hcu", "mcpu":arch})