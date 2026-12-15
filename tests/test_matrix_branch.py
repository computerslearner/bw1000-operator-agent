import unittest
from optimization.matrix_actions import fingerprint,materialize,options
from optimization.matrix_proposal import extract,check_intent,compiler_error
from optimization.matrix_branch import resolve,specialize,launch
from optimization.inherited_program import matrix_source
from optimization.body_edit import split_region,rewrite

TAIL=(257,1025,513)
SQUARE=(512,512,512)


def release():
    source=matrix_source("def build(*args):\n    pass\n","matmul_v1",{
        TAIL:"mm32x64x32_128_peel",SQUARE:"mm64x64x64_256_direct"})
    part=split_region(source,TAIL)
    return rewrite(source,TAIL,part["sha256"],part["body"],128)


class TestMatrixBranch(unittest.TestCase):
    def test_wrapper_only_extracts_editable_loop(self):
        info=resolve(release(),TAIL)
        parent=info["code"]
        candidate=parent.replace("T.serial(steps)","T.Pipelined(steps, num_stages=2)")
        self.assertIn("Pipelined",extract(parent,candidate))
        for tampered in (candidate.replace("import tilelang","import os",1),
                         candidate.replace("k-1","k-2"),candidate+"\nprint(1)"):
            with self.assertRaises(ValueError):
                extract(parent,tampered)
        with self.assertRaisesRegex(ValueError,"launch alone"):
            check_intent("改为 T.Pipelined 进行测试",parent,parent)
        self.assertIn("undeclared",compiler_error("x: error: use of undeclared identifier\ninfo "*100))

    def test_merged_fallback_and_multiple_targets(self):
        old=release()
        self.assertEqual(launch(resolve(old,SQUARE)),[64,64,64,256])
        first=specialize(old,{TAIL:([32,64,16,128],None)})
        self.assertEqual(resolve(old,SQUARE),resolve(first,SQUARE))
        second=specialize(first,{SQUARE:([64,64,32,256],None)})
        self.assertEqual(launch(resolve(second,TAIL)),[32,64,16,128])
        self.assertEqual(launch(resolve(second,SQUARE)),[64,64,32,256])
        both=specialize(old,{SQUARE:([64,64,32,256],None),TAIL:([32,64,16,128],None)})
        for dims in (SQUARE,TAIL):
            self.assertEqual(resolve(second,dims),resolve(both,dims))

    def test_failure_memory(self):
        info=resolve(release(),TAIL)
        cfg,body=launch(info),info["body"]
        tried={fingerprint(cfg,body),fingerprint([32,64,16,128],body)}
        choices=options("M04",cfg,body,tried)
        self.assertNotIn("32x64x32x128",choices)
        self.assertNotIn("32x64x16x128",choices)
        self.assertIn("32x64x64x128",choices)
        with self.assertRaisesRegex(ValueError,"repeated"):
            materialize("M04",TAIL,cfg,body.replace("ko","index"),tried)
        pipeline=body.replace("T.serial(steps)","T.Pipelined(steps,num_stages=2)")
        sig,new=materialize("M04",TAIL,cfg,pipeline,tried)
        self.assertNotIn(sig,tried)
        self.assertIn("T.Pipelined",new)

    def test_reject_invalid_changes(self):
        old=release()
        for cfg in ([32,64,32,256],[32,64,48,128],[64,64,16,32]):
            with self.assertRaises(ValueError):
                specialize(old,{TAIL:(cfg,None)})
        with self.assertRaises(ValueError):
            resolve(old,(1,2,3))
        with self.assertRaises(ValueError):
            specialize(old,{TAIL:([32,64,32,128],"A[0,0]=0\nT.gemm(A,B,acc)")})

    def test_ordinary_matmul_dtype(self):
        info=resolve(release(),SQUARE)
        with self.assertRaisesRegex(ValueError,"float16"):
            materialize("L01",SQUARE,launch(info),info["body"].replace("float16","float32"),set())
