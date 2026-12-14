import ast
import unittest

from analysis.gfx936_isa import extract
from optimization.matrix_mmac import tiles, specialize
from optimization.shape_registry import task_shapes


class StaticTests(unittest.TestCase):
    def test_full_tiles_only(self):
        for task in ("matmul_v1", "matmul_bias_silu_v1"):
            fallback = []
            for shape in task_shapes(task):
                dims = shape["values"]
                tile = tiles(*dims)
                if tile is None:
                    fallback.append(shape["shape_id"])
                else:
                    self.assertTrue(all(n % k == 0 for n, k in zip(dims, tile)))
            self.assertEqual(fallback, ["S01", "M04"])
            code = specialize("def build(*args, **kwargs):\n    return None\n", task)
            ast.parse(code)
            self.assertEqual("Bias" in code, task == "matmul_bias_silu_v1")
            self.assertIn("return _scalar_parent", code)
        self.assertEqual(tiles(64,320,32), (64,64,32))

    def test_exact_symbol_extent(self):
        table = (" [ 7] .text PROGBITS 001600 000002 000006 00 AX 0 0 256\n"
                 " 1: 001602 4 FUNC GLOBAL PROTECTED 7 mapped_kernel\n")
        self.assertEqual(extract(b"0000body", table, "mapped_kernel"), b"body")
        for invalid in (table.replace("1602","15ff"), table.replace(" 4 FUNC"," 8 FUNC"),
                        table.replace("mapped_kernel","other_kernel")):
            with self.assertRaises(ValueError):
                extract(b"0000body", invalid, "mapped_kernel")
