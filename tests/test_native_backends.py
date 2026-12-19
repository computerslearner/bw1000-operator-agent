import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class NativeBackendSourceTests(unittest.TestCase):
    def test_native_sources_keep_tilelang_fallbacks(self):
        for name in (
            "add_relu_fp16.py",
            "silu_fp16.py",
            "swiglu_fp16.py",
            "matmul_fp16.py",
            "matmul_bias_silu_fp16.py",
        ):
            source = (ROOT / "kernels/hcu" / name).read_text(encoding="utf-8")
            ast.parse(source)
            self.assertIn("tilelang.compile", source, name)

    def test_worker_forwards_native_backend_bindings(self):
        source = (ROOT / "runner/environment.py").read_text(encoding="utf-8")
        for name in (
            "HLK_MATRIX_FP16_LIBRARY",
            "HLK_ELEMENTWISE_REDUCE_LIBRARY",
            "HLK_SMALL_MATMUL_LIBRARY",
            "HLK_ELEMENTWISE_LIBRARY",
        ):
            self.assertIn(name, source)

    def test_softmax_backend_keeps_measured_dispatch_and_fallback(self):
        source = (ROOT / "kernels/hcu/softmax_fp16.py").read_text(encoding="utf-8")
        ast.parse(source)
        self.assertIn("HLK_ELEMENTWISE_REDUCE_LIBRARY", source)
        self.assertIn("native_shapes", source)
        self.assertIn("tilelang.compile", source)

    def test_native_library_exports_are_registered(self):
        source = (ROOT / "scripts/elementwise_reduce_library.cpp").read_text(encoding="utf-8")
        for symbol in ("silu_fp16", "add_relu_fp16", "swiglu_fp16", "reduce_sum_fp16", "softmax_fp16"):
            self.assertIn(f'extern "C" int {symbol}', source)

    def test_softmax_library_exports_measured_kernel(self):
        source = (ROOT / "scripts/elementwise_reduce_library.cpp").read_text(encoding="utf-8")
        self.assertIn('extern "C" int softmax_fp16_opt', source)
        self.assertIn("softmax_small_wave64", source)
