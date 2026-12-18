import unittest
from types import SimpleNamespace
import os
from optimization.body_edit import route, split_region, rewrite, validate, signature, launch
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
    def test_signature(self):
        self.assertEqual(signature(BODY,128), signature(BODY.replace("j","index"),128))
        self.assertNotEqual(signature(BODY,128), signature(BODY,256))
        self.assertNotEqual(signature(BODY,128), signature(BODY.replace("= X","= -X"),128))
        for fragment, detail in [("...", "placeholder"),("  ","empty"),(BODY+" + q","undefined")]:
            with self.assertRaisesRegex(ValueError,detail):
                signature(fragment,128)

    def test_compact_schema_is_opt_in(self):
        from agent.model_backends import ChatCompletionsBackend
        cfg=dict(name="mock",max_tokens=2600,temperature=0)
        request=ChatCompletionsBackend().request
        schema={"type":"object"}
        standard=request(cfg,"",{},schema)
        self.assertIn("response_format",standard)
        self.assertNotIn("structured_outputs",standard)
        compact=request(dict(cfg,compact_vllm_json=True),"",{},schema)
        self.assertNotIn("response_format",compact)
        self.assertEqual(compact["structured_outputs"],{"json":schema,"disable_any_whitespace":True})

    def test_legacy_transport_overrides_compact_flag(self):
        from agent.model_backends import ChatCompletionsBackend
        cfg = dict(name="mock", max_tokens=2600, temperature=0,
                   compact_vllm_json=True, structured_output_transport="response_format_v1")
        legacy = ChatCompletionsBackend().request(cfg, "", {}, {"type": "object"})
        self.assertIn("response_format", legacy)
        self.assertNotIn("structured_outputs", legacy)

    def test_explicit_matrix_dtype(self):
        with self.assertRaisesRegex(ValueError,"three positional"):
            validate('T.gemm(A,B,acc,dtype="float32")',True)

    def test_joint_launch(self):
        src = matrix_source(LAYER,"matmul_v1",{DIMS:"mm32x64x32_128_peel"})
        part = split_region(src,DIMS)
        def edit(tile,threads):
            return rewrite(src,DIMS,part["sha256"],part["body"],threads,tile)
        self.assertEqual(launch(route(edit([64,64,16],256),DIMS)),[64,64,16,256])
        for tile,threads in [([32,64,16],256),([64,64,24],128),([64,64,16],512)]:
            with self.assertRaises(ValueError):
                edit(tile,threads)
        with self.assertRaisesRegex(ValueError,"496,512"):
            preflight("tail",part["body"].replace("serial(steps)","serial(steps-1)"),[64,64,16],DIMS)

    @unittest.skipUnless(os.name=="posix","Linux source runner")
    def test_lineage(self):
        from agent.body_policy import parent_view
        part = split_region(LAYER,(2048,8192))
        store = {}
        t=SimpleNamespace(anchor="g0",anchor_src=LAYER,part=part,key="layer",target="L04",
            dims={"L04":[2048,8192]},store=SimpleNamespace(load=store.__getitem__))
        rows=[]
        for i,body in enumerate((BODY, BODY.replace("X[row,j]", "X[row,j]+1"), BODY+"+2")):
            cid=str(i)
            src=rewrite(LAYER,t.dims["L04"],part["sha256"],body,128)
            store[cid]=SimpleNamespace(files={"generated.py":src.encode()})
            rows.append(dict(candidate=cid,proposal=dict(body=body,threads=128)))
            self.assertEqual(parent_view(t,"feedback",rows,cid)["editable"],body)
            self.assertEqual(parent_view(t,"blind",rows,cid)["parent"],"g0")
        store["2"]=store["1"]
        with self.assertRaisesRegex(ValueError,"replay"):
            parent_view(t,"feedback",rows,"2")

    @unittest.skipUnless(os.name=="posix","Linux source runner")
    def test_recovery_dispatch(self):
        from agent.body_recovery import graft
        from agent.body_confirmation import merge_body
        src=matrix_source(LAYER,"matmul_v1",{DIMS:"mm32x64x32_128_peel"})
        part=split_region(src,DIMS)
        release=rewrite(src,DIMS,part["sha256"],part["body"],128)
        other=(512,512,512)
        donor=matrix_source(LAYER,"matmul_v1",{other:"mm64x64x32_256_pipe"})
        merged=graft(release,{other:donor})
        self.assertEqual(launch(route(merged,other)),[64,64,32,256])
        self.assertEqual(route(merged,DIMS)["code"],route(release,DIMS)["code"])
        self.assertEqual(graft(release,{}),release)
        trial=rewrite(src,DIMS,part["sha256"],part["body"],256,[64,64,32])
        final=merge_body(merged,trial,DIMS)
        self.assertEqual(launch(route(final,DIMS)),[64,64,32,256])
        self.assertEqual(route(final,other)["code"],route(merged,other)["code"])
        with self.assertRaises(ValueError):
            graft(merged,{other:donor})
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
        renamed=body.replace("row0","ax").replace("col0","bx2").replace("r =","rr =").replace("[r,","[rr,")
        self.assertIn("193",counterexample("fused-tail",renamed,[64,64,32],DIMS))
        self.assertIsNone(counterexample("fused-tail",body.replace("m - bm","m - 1").replace("n - bn","n - 1")))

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
