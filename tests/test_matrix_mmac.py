import ast
import unittest

from analysis.gfx936_isa import extract
from optimization.matrix_mmac import fused_tiles, tiles, specialize
from optimization.shape_registry import task_shapes


class StaticTests(unittest.TestCase):
    def test_matrix_memory_bound_and_legacy_cap(self):
        from optimization.device_worker import scoring_memory
        for key in ("matmul_v1", "matmul_bias_silu_v1"):
            matrix = dict(task_key=key, shape_spec="v2")
            self.assertEqual(scoring_memory(matrix), "16g")
            self.assertEqual(scoring_memory(dict(matrix, scorer_memory="4g")), "4g")
            self.assertEqual(scoring_memory(dict(task_key=key)), "4g")
        self.assertEqual(scoring_memory(dict(task_key="reduce_sum_v1", shape_spec="v2")), "4g")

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
            self.assertEqual(fallback, ["S01", "S02", "M04"])
            code = specialize("def build(*args, **kwargs):\n    return None\n", task)
            ast.parse(code)
            self.assertEqual("Bias" in code, task == "matmul_bias_silu_v1")
            self.assertIn("return _scalar_parent", code)
        self.assertEqual(tiles(64,320,32), (64,64,32))
        self.assertEqual(tiles(1024,1024,1024), (128,128,32))
        self.assertEqual(tiles(512,4096,4096), (128,256,32))
        self.assertEqual(tiles(4096,512,4096), (256,128,32))
        self.assertEqual(fused_tiles(512,4096,4096), (128,128,32))
        self.assertEqual(fused_tiles(4096,512,4096), (128,128,32))

    def test_exact_symbol_extent(self):
        table = (" [ 7] .text PROGBITS 001600 000002 000006 00 AX 0 0 256\n"
                 " 1: 001602 4 FUNC GLOBAL PROTECTED 7 mapped_kernel\n")
        self.assertEqual(extract(b"0000body", table, "mapped_kernel"), b"body")
        for invalid in (table.replace("1602","15ff"), table.replace(" 4 FUNC"," 8 FUNC"),
                        table.replace("mapped_kernel","other_kernel")):
            with self.assertRaises(ValueError):
                extract(b"0000body", invalid, "mapped_kernel")
