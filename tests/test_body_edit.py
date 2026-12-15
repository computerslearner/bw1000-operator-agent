import unittest
from types import SimpleNamespace
import os
from optimization.body_edit import route, split_region, rewrite, validate
from optimization.body_probes import preflight
from optimization.inherited_program import matrix_source
from analysis.body_replay import counterexample, layer_probe, matrix_probe

LAYER = """def build(M,N,block=256,threads=128):
    kernel_threads = 1
    @T.prim_func
    def main(X,Gamma,Beta,Y):
        with T.Kernel(M, threads=kernel_threads) as (row,):
            for j in T.serial(N):
                Y[row,j] = X[row,j]
    return tilelang.compile(main)
"""
BODY = """for j in T.Parallel(N):
    Y[row,j] = X[row,j]"""
DIMS = (257,1025,513)


class BodyTests(unittest.TestCase):
    def test_dispatch(self):
        code=matrix_source(LAYER,"matmul_v1",{DIMS:"mm32x64x32_128_peel"})
        self.assertEqual(route(code,DIMS)["function"],"_make_peel_1")
        self.assertEqual(route(code,(512,512,512))["function"],"_scalar_parent")

    def test_replay_peel_and_protected_rounding(self):
        code=matrix_source(LAYER,"matmul_bias_silu_v1",{DIMS:"mm32x64x32_128_peel"})
        part=split_region(code,DIMS)
        out=rewrite(code,DIMS,part["sha256"],part["body"],128)
        self.assertIn("return _body_variant(*dims, 32, 64, 32, 128)",out)
        self.assertEqual(out.count("A[by*bm+i,k-1]"),2)
        self.assertEqual(out.count("T.Cast(\"float32\", Bias"),2)
        self.assertEqual(route(out,DIMS)["function"],"_body_variant")

    def test_layer(self):
        part=split_region(LAYER,(2048,8192))
        code=rewrite(LAYER,(2048,8192),part["sha256"],BODY,256)
        self.assertIn("kernel_threads = 256",code)
        self.assertEqual(route(code,(10,12))["function"],"_body_fallback")
        with self.assertRaises(ValueError):
            rewrite(LAYER,(2048,8192),"bad",BODY,256)

    def test_protected(self):
        for bad in ("import os","X[row, 0] = 1","T.copy(Y,X)", "T.Kernel(2)",
                    "T.import_source('a')","T.__dict__","T.gemm = 1",
                    "q=T.alloc_fragment((N,), 'float32')\nq=X\nq[0]=0",
                    "q=X\nq[0]=0","T.fill(Gamma,0)", "T.foo()","def f(): pass"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate(bad+"\n"+BODY,False)

    def test_layer_error(self):
        code="""s=T.alloc_fragment((N,), 'float32')
for i in T.Parallel(N):
    d=X[row,i]
    s[i]=d*d
for i in T.Parallel(N):
    Y[row,i]=s[i]"""
        with self.assertRaisesRegex(ValueError,"Squared"):
            preflight("layer",code)

    def test_missing_tile(self):
        body="""for ko in T.serial(steps - 1):
    a=T.alloc_fragment((bm,bk),'float16')
    b=T.alloc_fragment((bk,bn),'float16')
    T.gemm(a,b,acc)"""
        with self.assertRaisesRegex(ValueError,"480,512"):
            preflight("tail",body)
        self.assertEqual(matrix_probe("tail",body)["loop_spans"],[480])
        preflight("tail",body.replace("steps - 1","steps"))
        with self.assertRaisesRegex(ValueError,"float32"):
            preflight("fused-tail",body.replace("steps - 1","steps"))

    def test_layer_alternating_probe(self):
        self.assertTrue(layer_probe(BODY)["exact"])
        squared=BODY.replace("X[row,j]","X[row,j]*X[row,j]")
        self.assertEqual(layer_probe(squared)["observed"],[1.,1.])
        self.assertIn("unsquared",counterexample("layer",squared))

    def test_shifted_boundary(self):
        body="""for ko in T.serial(steps):
    a=T.alloc_fragment((bm,bk),'float32')
    b=T.alloc_fragment((bk,bn),'float32')
    row0 = T.min(by * bm, m - bm)
    col0 = T.min(bx * bn, n - bn)
    for u,v in T.Parallel(bm,bk):
        r = row0 + u
        c = col0 + v
        a[u,v]=A[r,c]
        b[u,v]=B[r,c]
    T.gemm(a,b,acc)"""
        self.assertIn("225",counterexample("fused-tail",body))

    @unittest.skipUnless(os.name=="posix", "server model client uses fcntl")
    def test_blind(self):
        from agent.body_policy import prompt
        t=SimpleNamespace(target="L04",key="layer",task="layernorm_compat_v1",
            anchor="original",dims={"L04":[2048,8192]},facts={"hardware":{}},
            part=split_region(LAYER,(2048,8192)))
        prior=[dict(candidate="best",proposal=dict(body=BODY,threads=256),
                    observed={"torch":2.5})]
        blind,_=prompt(t,"blind",prior,"best",{"kernel_median_us":2.0})
        full,_=prompt(t,"feedback",prior,"best",{"kernel_median_us":2.0})
        self.assertNotIn("profile",blind)
        self.assertNotIn("winner",blind)
        self.assertNotIn("observation",blind["prior"][0])
        self.assertEqual(full["editable"],BODY)
        self.assertEqual(full["winner"],"best")
        self.assertEqual(blind["editable"],t.part["body"])

    @unittest.skipUnless(os.name=="posix", "device runner uses fcntl")
    def test_noise(self):
        from agent.body_search import better
        row=dict(speedup=1.25,reference=dict(relative_iqr=.1),candidate=dict(relative_iqr=.15))
        self.assertFalse(better({"shapes":{"L04":row}},"L04"))
        row["candidate"]["relative_iqr"]=.05
        self.assertTrue(better({"shapes":{"L04":row}},"L04"))
