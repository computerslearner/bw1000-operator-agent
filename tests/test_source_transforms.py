import ast
import unittest
from pathlib import Path

from optimization.source_transforms import specialize, template_signature, map_columns
from runner.contract import ROOT


class TransformTests(unittest.TestCase):
    def test_storage_specialization_removes_dead_kernels_but_preserves_rounding(self):
        source=(ROOT/"kernels/hcu/residual_rmsnorm_fp16.py").read_text()
        retain=specialize(source,{"strategy":"retain","tile":None})
        recompute=specialize(source,{"strategy":"recompute","tile":None})
        writeback=specialize(source,{"strategy":"writeback","tile":None})
        for value in (retain,recompute,writeback):ast.parse(value)
        self.assertNotIn("def materialize",retain)
        self.assertIn("def materialize",writeback)
        self.assertNotIn("retained =",recompute)
        self.assertIn("T.Cast('float16'",recompute)
        self.assertNotEqual(retain,recompute)

    def test_structural_signature_does_not_ignore_numerical_changes(self):
        source=(ROOT/"kernels/hcu/matmul_bias_silu_fp16.py").read_text()
        variant=source.replace('STRATEGY = "full"','STRATEGY = "partial"').replace("tile_m = 16","tile_m = 32")
        self.assertEqual(template_signature(source),template_signature(variant))
        altered=source.replace('c = T.Cast("float16", accum[i, j])','c = T.Cast("float32", accum[i, j])')
        self.assertNotEqual(template_signature(source),template_signature(altered))

    def test_column_mapping_expands_fragments_and_preserves_cast_boundaries(self):
        source="""import tilelang.language as T
def build(m,n,k,*,block=256,threads=128):
    def main(A,B,Bias,C):
        with T.Kernel(m,n,threads=threads) as (row,col):
            acc=T.alloc_fragment((1,), "float32")
            rounded=T.alloc_fragment((1,), "float16")
            T.clear(acc)
            for kk in T.serial(k):
                acc[0]+=T.Cast("float32",A[row,kk])*T.Cast("float32",B[kk,col])
            rounded[0]=T.Cast("float16",acc[0])
            value=T.Cast("float16",T.Cast("float32",rounded[0])+T.Cast("float32",Bias[col]))
            C[row,col]=value
    return tilelang.compile(main)
"""
        changed,proof=map_columns(source,64)
        ast.parse(changed)
        self.assertIn("T.ceildiv(n, 64)",changed)
        self.assertIn("T.Parallel(64)",changed)
        self.assertIn("acc[p3_lane]",changed)
        self.assertEqual(proof["column_tile"],64)
        self.assertEqual(proof["rounding_casts_before"],proof["rounding_casts_after"])
        with self.assertRaises(ValueError):
            map_columns(source.replace("acc[0]+=","acc[1]+="),64)
