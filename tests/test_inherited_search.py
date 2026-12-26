import ast
from types import SimpleNamespace
import unittest

from agent.inherited_policy import menu, resolve, payload
from agent.inherited_search import advance, pt_pass, reject
from optimization.inherited_program import matrix_source, mapping, canonical
from optimization.shape_registry import task_shapes


class InheritanceTests(unittest.TestCase):
    def test_verified_index_source(self):
        from optimization.grid_edit import verified_expression
        for expr in ("x","x//0","x+y","0","x**2", "y.attr","f(x)", "1-x"):
            with self.assertRaises(ValueError):
                verified_expression(expr,8,4)
        self.assertEqual(verified_expression("(x+y)%nx",8,4),"(x + y) % nx")
        code=matrix_source("def build(*dims):\n    pass", "matmul_v1",
                           {(512,512,512):"mm64x64x32_256_direct@(x+y)%nx"})
        ast.parse(code)
        self.assertIn("bx = (x + y) % nx",code)

    def test_row_composition(self):
        from optimization.inherited_rows import options,source
        stub = "def build(*dims):\n    pass"
        for t in ("rmsnorm_v1","residual_rmsnorm_v1","layernorm_compat_v1","softmax_v1"):
            self.assertNotIn("group2x64",options(t,(257,1003)))
            text=source(stub,t,{(128,1024):"group2x64",(512,4096):"row256"})
            ast.parse(text)
            self.assertIn("def _grouped",text)
            self.assertEqual(1,text.count("def build("))
        code=source(stub,"reduce_sum_v1",{(512,4096):"dual256",(128,1024):"packed128"})
        ast.parse(code)
        self.assertIn("threads=256",code)
    def test_chaining_does_not_erase_tile_or_other_keys(self):
        dims = {"x":[512,4096,4096],"y":[257,1025,513]}
        seed = {"x":"mm128x128x32_256_direct","y":"G0"}
        next_ = resolve("matmul_v1",dims,seed,{"x":"load_lds"})
        current = resolve("matmul_v1",dims,next_,{"x":"bk16"})
        self.assertEqual(current,{"x":"mm128x128x16_256_lds","y":"G0"})
        self.assertEqual(seed["x"],"mm128x128x32_256_direct")

    def test_budget_and_tail(self):
        self.assertFalse(mapping("mm128x128x32_256_pipe").allowed([512]*3,True))
        self.assertTrue(mapping("mm128x128x32_256_pipe").allowed([512]*3,False))
        self.assertFalse(mapping("mm64x64x32_128_peel").allowed([512]*3,False))
        opts=menu("matmul_v1",{"x":[257,1025,513]},{"x":"G0"},[])
        self.assertIn("mm64x64x32_128_peel",opts["x"])
        self.assertNotIn("load_lds",opts["x"])
        self.assertEqual(mapping("mm64x64x32_128_peel").resources([512]*3,False)["blocks"],64)
        self.assertEqual(canonical("matmul_v1","mm64x64x32"),"mm64x64x32_256_direct")

    def test_all_static_builds_and_rounding(self):
        for task in ("matmul_v1","matmul_bias_silu_v1"):
            dims = {r["shape_id"]:r["values"] for r in task_shapes(task)}
            start = dict.fromkeys(dims,"G0")
            for key, names in menu(task,dims,start,[]).items():
                for name in names[:-1]:
                    code = matrix_source("def build(*dims):\n    pass",task,{tuple(dims[key]):name})
                    ast.parse(code)
                    if "bias" in task:
                        self.assertIn('d = T.Cast("float16"',code)
                        self.assertIn("16x16x8f32",code)
                    if "peel" in name:
                        self.assertIn("k-1",code)
                        self.assertIn("steps = k//bk",code)
                        self.assertIn("if by*bm+i < m",code)

    def test_blind_has_no_results(self):
        t=SimpleNamespace(task="test",dims={"m":[1]},facts=dict(hardware={},profile="private"))
        past=[dict(edits={"m":"keep"},observed="outcome")]
        args=({},dict(m="winner"),past,{},{"m":"speed"})
        blind=payload(t,"blind",*args)
        for name in ("winner","outcome"):
            self.assertNotIn(name,str(blind))
            self.assertIn(name,str(payload(t,"feedback",*args)))
        self.assertEqual(blind["seed_vs_torch"],args[-1])

    def test_local_advancement_and_unchanged_verification(self):
        before=dict(a="g1",b="g2",c="g3")
        child=dict(a="x",b="y",c="g3")
        visited={"a":{"g1"},"b":{"g2"},"c":{"g3"}}
        def stat(value):
            stats=dict(relative_iqr=.01)
            return dict(reference=stats,candidate=stats,speedup=value)
        stats=dict(a=stat(1.5),b=stat(.7),c=stat(1.0))
        values=dict.fromkeys(child,1)
        selected,_,log=advance(before,child,before,child,visited,values,stats,.03,values)
        self.assertEqual(selected,dict(a="x",b="g2",c="g3"))
        self.assertEqual(log["b"][-1],"loss")
        with self.assertRaises(ValueError):
            advance(before,child,before,dict(child,c="other"),visited,values,stats,.03,values)
        self.assertEqual(reject(["a","b"],dict(shapes=dict(a=dict(status="gain"),b=dict(status="unstable")))),{"b"})

    def test_strict_torch_only_target(self):
        row=dict(pytorch=[1.501,1.51,1.5001],g0=[1.06]*3,pytorch_relative_iqr=[.1]*3)
        self.assertTrue(pt_pass(row))
        row["pytorch"][0]=1.5
        self.assertFalse(pt_pass(row))
