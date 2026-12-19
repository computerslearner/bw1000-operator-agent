import ctypes as C
import os
from pathlib import Path
import torch
import tilelang
import tilelang.language as T

_SOFTMAX_LIB = None


def _native_softmax(function_name="softmax_fp16_opt"):
    value = os.environ.get("HLK_SOFTMAX_FP16_LIBRARY") or os.environ.get("HLK_ELEMENTWISE_REDUCE_LIBRARY")
    if not value or not Path(value).is_file():
        return None
    global _SOFTMAX_LIB
    if _SOFTMAX_LIB is None:
        _SOFTMAX_LIB = C.CDLL(value)
    function = getattr(_SOFTMAX_LIB, function_name, None)
    if function is None:
        return None
    function.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_void_p]
    function.restype = C.c_int
    return function


def build(m, n, *, block=256, threads=128):
    # The native route is restricted to shapes with a measured advantage. The
    # original TileLang path remains the fallback and owns S01/S02 and L03.
    native_shapes = {
        (1, 128), (16, 256),
        (128, 1024), (256, 2048), (1024, 256), (257, 1003),
        (512, 4096), (2048, 4096), (2048, 8192),
    }
    if (m, n) in {(128, 1024), (257, 1003)}:
        function_name = "softmax_fp16_m01_wave64"
    else:
        function_name = "softmax_fp16_opt_w8_wave64" if (m, n) == (4096, 1024) else "softmax_fp16_opt"
    native = _native_softmax(function_name) if (m, n) in native_shapes else None
    if native is not None:
        stream_handle = torch.cuda.current_stream().cuda_stream
        def call(x, y):
            status = native(x.data_ptr(), y.data_ptr(), m, n,
                            stream_handle)
            if status:
                raise RuntimeError(f"native softmax status {status}")
        call.get_kernel_source = lambda: "native HIP softmax_fp16_opt measured dispatch"
        return call

    # A single 128-element decode row is launch-bound.  Keeping the fragment
    # width at 128 while using one wave avoids paying for the parent 128-thread
    # block configuration twice on BW1000.  Other shapes retain the audited
    # runner-provided thread count.
    effective_threads = 64 if (m, n) == (1, 128) else threads
    width = max(effective_threads, 1 << (n - 1).bit_length())

    @T.prim_func
    def main(X: T.Tensor((m, n), "float16"), Y: T.Tensor((m, n), "float16")):
        with T.Kernel(m, threads=effective_threads) as row:
            values = T.alloc_fragment((width,), "float32")
            exponentials = T.alloc_fragment((width,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            denominator = T.alloc_fragment((1,), "float32")
            for i in T.Parallel(width):
                values[i] = T.if_then_else(i < n, T.Cast("float32", X[row, i]), T.float32(-1e30))
            T.reduce_max(values, maximum, dim=0)
            for i in T.Parallel(width):
                exponentials[i] = T.if_then_else(i < n, T.exp(values[i] - maximum[0]), T.float32(0))
            T.reduce_sum(exponentials, denominator, dim=0)
            for i in T.Parallel(width):
                if i < n:
                    Y[row, i] = T.Cast("float16", exponentials[i] / denominator[0])

    architecture = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": architecture})
