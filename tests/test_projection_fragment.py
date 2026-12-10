import ast
import unittest
from agent.projection_fragment import assemble,sha,validate
from agent.projection_fragment_probe import CASES,verdict

PARENT = '''import tilelang.language as T
def build(M,N,K,block=256,threads=128):
    @T.prim_func
    def f(A,B,Bias,Out):
        with T.Kernel(T.ceildiv(M*N,threads),threads=threads) as bx:
            acc = T.alloc_fragment((threads,), "float32")
            T.clear(acc)
            for k in T.serial(K):
                for t in T.Parallel(threads):
                    acc[t] += A[bx,k]*B[k,t]
            for t in T.Parallel(threads):
                Out[bx,t] = acc[t] + Bias[t]
    return f
'''
def packet(**overrides):
    return dict(dict(parent_source_sha256=sha(PARENT),selection="4 if K > 64 else 1",
                     body="for t in T.Parallel(threads):\n    acc[t] += T.float32(1)"),**overrides)

class FragmentContractTests(unittest.TestCase):
    def test_composition_preserves_original_statements(self):
        bundle, rec = assemble(PARENT,packet())
        text = bundle["files"][0]["content"]
        before=ast.parse(PARENT).body[1].body[0].body[0].body
        after=ast.parse(text).body[1].body[2].body[0].body
        self.assertEqual(ast.dump(after[2].orelse[0]),ast.dump(before[2]))
        self.assertEqual(ast.dump(after[-1]),ast.dump(before[-1]))
        self.assertEqual(sha(text),rec["rebuilt_source_sha256"])
        self.assertEqual(assemble(PARENT,packet()),(bundle,rec))

    def test_wrong_parent_and_out_of_scope_edits(self):
        for blob in (packet(parent_source_sha256="wrong"),packet(body="A[0,0]=1"),packet(body="Out[0,0]=1"),
                     packet(body="acc = A"),packet(selection="torch.tensor(4)"),packet(selection="3 if K < 90 else 4"),packet(selection="8\nx=9")):
            with self.subTest(blob=blob), self.assertRaises(ValueError):
                validate(blob,PARENT)

    def test_unsupported_parent_fails_before_dispatch(self):
        parent=PARENT.replace("T.serial(K)","T.serial(2*K)")
        with self.assertRaises(ValueError):
            assemble(parent,packet(parent_source_sha256=sha(parent)))

    def test_fresh_parent_requires_joint_device_evidence(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from agent.projection_fragment import select_parent
        first = dict(candidate="first",status="counterexample_fail",independent_validation="bound")
        state = dict(task="matmul_bias_silu_v1",attempts=[first])
        config = dict(joint_projection={"eight_sha256":"spec"})
        proof = dict(references={"public_projection":"joint"},candidate="first",extra_passed=True)
        parent = SimpleNamespace(files={"generated.py":PARENT.encode()},manifest={"entry":"generated.py"})
        with patch("agent.generation_evidence.checked",return_value="log"), patch("agent.generation_evidence.read",return_value=proof), patch("optimization.candidates.CandidateStore.load",return_value=parent):
            actual,settings=select_parent(state,config)
            self.assertIs(actual,parent)
            self.assertEqual(settings["joint_parent"],dict(report="joint",candidate="first"))
            self.assertNotIn("joint_parent",config)
            proof["candidate"]="wrong"
            self.assertIsNone(select_parent(state,config))
            proof["candidate"]="first"
            parent.files["generated.py"]=b"def build(): pass"
            self.assertIsNone(select_parent(state,config))

    def test_schema_binds_parent_and_leaves_body_to_model(self):
        from agent.projection_fragment import FragmentAdvisor,MODE,SCHEMA_MODE
        config=dict(name="q",temperature=0.2,max_tokens=4096,enable_thinking=True,generation_repair=MODE)
        plain=FragmentAdvisor(config,PARENT).request_data({"task":"t"})
        guided=FragmentAdvisor(dict(config,generation_repair=SCHEMA_MODE),PARENT).request_data({"task":"t"})
        spec=guided.pop("response_format")["json_schema"]["schema"]
        self.assertEqual(plain,guided)
        self.assertEqual(spec["properties"]["parent_source_sha256"]["enum"],[sha(PARENT)])
        self.assertEqual(spec["properties"]["body"],{"type":"string"})

    def test_probe_requires_all_tails_and_guards(self):
        rows=[dict(shape=list(c[:3]),groups=c[3],depth=(32 if c[3]==8 else 16),bad=0,
                   guards=True,inputs_unchanged=True) for c in CASES]
        self.assertTrue(verdict({"rows":rows}))
        for field,value in (("bad",1),("guards",False),("inputs_unchanged",False)):
            self.assertFalse(verdict({"rows":[dict(rows[0],**{field:value}),*rows[1:]]}))
        with self.assertRaises(ValueError):
            verdict({"rows":rows[:-1]})
