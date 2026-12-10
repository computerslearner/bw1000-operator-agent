import json
from pathlib import Path
import textwrap
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent import generation_joint_projection as joint
from agent.generation_kernel_checks import kernel_findings

def check(body):
    source = "import tilelang.language as T\nN=16\ndef build(captured):\n    @T.prim_func\n    def kernel(A):\n"
    return kernel_findings(source + textwrap.indent(textwrap.dedent(body), "        "), "candidate.py")

class KernelChecks(unittest.TestCase):
    def test_unbound_scratch_and_valid_lexical_bindings(self):
        rows=check("""
            partial = T.alloc_local((1,), "float32")
            acc[0] = partial[0] + A[0] + captured[0]
        """)
        self.assertEqual([(r["kind"],r["detail"]) for r in rows],[("unbound_buffer","acc")])

    def test_guard_tracks_lane_alias(self):
        rows=check("""
            for i in T.Parallel(N):
                row = i * 2
                if row < N:
                    for j in T.Parallel(N):
                        A[i,j] = 0
        """)
        self.assertEqual([r["kind"] for r in rows],["guarded_nested_parallel"])

    def test_adjacent_and_multiaxis_parallel_are_legal(self):
        rows=check("""
            for i in T.Parallel(N):
                for j in T.Parallel(N):
                    A[i,j] = 0
            for i,j in T.Parallel(N,N):
                if j < N:
                    A[i,j] = captured[i]
        """)
        self.assertFalse(rows)

    def test_lane_binding_between_parallel_loops(self):
        rows=check("""
            for i in T.Parallel(N):
                row=i+N
                for j in T.Parallel(N):
                    A[row,j]=0
        """)
        self.assertEqual([r["kind"] for r in rows],["binding_between_parallel_loops"])

    def test_unrelated_condition_is_deferred_to_compiler(self):
        self.assertFalse(check("""
            for i in T.Parallel(N):
                if N > 1:
                    for j in T.Parallel(N):
                        A[i,j] = 0
        """))

class JointProjectionTests(unittest.TestCase):
    def setUp(self):
        self.option={"eight_sha256":joint.ref(joint.EIGHT)["sha256"]}
        self.public={"mode":"basic","sha256":joint.ref(joint.worker.SPEC)["sha256"]}
        self.spec=joint.specification(self.option,joint.worker.TASK,self.public)
        self.rows=[{**{k:c[k] for k in ("shape","position","input_sha256")},
                    "formal":dict(P=1,C=1,D=1,Y=1),"check":{"status":"provisional_pass"}}
                   for c in self.spec["cases"]]

    def test_requires_ordered_complete_inputs(self):
        self.assertEqual(len(self.rows),3)
        self.assertTrue(joint.worker.verdict(self.rows,self.spec))
        for incorrect in (self.rows[:-1],self.rows[:2]+self.rows[:1],list(reversed(self.rows))):
            with self.assertRaises(ValueError):
                joint.worker.verdict(incorrect,self.spec)
        with self.assertRaises(ValueError):
            joint.specification({"eight_sha256":"wrong"},joint.worker.TASK,self.public)

    def test_fresh_request_gets_all_shapes_without_mutating_repair_payload(self):
        geometry = joint.ROOT / "configs/matmul_bias_silu_geometry_feedback_v1.json"
        strategy={"geometry_sha256":joint.ref(geometry)["sha256"],**self.option}
        base={"task":{"task_key":joint.worker.TASK},"public_projection":{"shapes":[r["shape"] for r in self.rows[:2]]}}
        first=joint.first_draft_context(base,strategy)
        self.assertEqual(first["public_projection"]["shapes"],[r["shape"] for r in self.rows])
        self.assertEqual(len(base["public_projection"]["shapes"]),2)
        repair=base | {"previous_result":{}}
        self.assertIs(joint.first_draft_context(repair,strategy),repair)
        with self.assertRaises(ValueError):
            joint.first_draft_context(base,dict(strategy,eight_sha256="mismatch"))

    def test_verifier_replays_raw_log_and_source_identity(self):
        state=dict(task=joint.worker.TASK,plan={"threads":128},validation_pci="p")
        candidate=SimpleNamespace(id="c",manifest_sha256="m")
        data=dict(pci="p",rows=self.rows,worker=joint.ref(Path(joint.worker.__file__)),
                  candidate="c",manifest="m",plan=state["plan"],spec="spec",log="log",passed=True)
        with patch.object(joint,"checked",side_effect=lambda v:v), patch.object(joint,"read",side_effect=lambda key: {"proof":data,"spec":self.spec}[key] if isinstance(key,str) else json.loads(key.read_bytes())), patch.object(joint.worker,"observation",return_value={"pci":"p","rows":self.rows}):
            self.assertTrue(joint.verify("proof",state,candidate,self.option,self.public)["passed"])
            data["candidate"]="other"
            with self.assertRaises(ValueError):
                joint.verify("proof",state,candidate,self.option,self.public)
            data["candidate"]="c"
            self.rows[-1]["check"]["status"]="numeric_fail"
            with self.assertRaises(ValueError):
                joint.verify("proof",state,candidate,self.option,self.public,require_pass=False)
            data["passed"]=False
            with self.assertRaises(ValueError):
                joint.verify("proof",state,candidate,self.option,self.public)


class ConditionalLoopBoundChecks(unittest.TestCase):
    source = ("import tilelang.language as T\nK=129\n@T.prim_func\ndef kernel(A):\n"
              "    for tile in T.serial(7):\n"
              "        end = tile * 16 + 16\n"
              "        if end > K:\n"
              "            end = K\n"
              "        for k in T.serial(tile * 16, end):\n"
              "            A[k] = 0.0\n")

    def test_reports_the_rebound_definition_and_consumer(self):
        from agent.generation_kernel_checks import conditional_loop_bound_findings
        rows=conditional_loop_bound_findings(self.source,"generated.py")
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["variable"],"end")
        self.assertEqual((rows[0]["declaration_line"],rows[0]["line"],rows[0]["use_line"]),(6,8,9))

    def test_mutable_storage_and_single_expression_keep_their_semantics(self):
        from agent.generation_kernel_checks import conditional_loop_bound_findings
        mutable=self.source.replace("    for tile", '    end = T.alloc_var("int32",0)\n    for tile',1)
        expression=self.source.replace("        end = tile * 16 + 16\n        if end > K:\n            end = K\n",
                                       "        end = T.min(tile * 16 + 16,K)\n")
        ordinary=self.source.replace("@T.prim_func\n","")
        for source in (mutable,expression,ordinary):
            self.assertEqual(conditional_loop_bound_findings(source,"generated.py"),[])

    def test_precheck_is_explicit_and_preserves_the_submitted_bytes(self):
        from tempfile import TemporaryDirectory
        from runner.contract import ROOT
        from runner.process import save
        from agent.generation_kernel_checks import precheck
        body={"files":[{"path":"generated.py","content":self.source}]}
        with TemporaryDirectory(dir=ROOT/"temp") as tmp:
            work=Path(tmp);save(work/"normalized.json",body)
            before=(work/"normalized.json").read_bytes()
            precheck(body,work)
            with self.assertRaisesRegex(ValueError,"conditional_loop_bound_rebinding"):
                precheck(body,work,check_loop_bounds=True)
            self.assertEqual((work/"normalized.json").read_bytes(),before)
            finding=json.loads((work/"kernel-precheck.json").read_bytes())["findings"][0]
            self.assertEqual(finding["variable"],"end")
