"""CPU-only integration, with no model service, kernel compilation or GPU dispatch."""
import ast
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import agent.exploration as engine
from agent.matrix_fringe import FRINGE
from agent.matrix_paths import DIRECT, MANUAL
from analysis.exploration_gate import summarize
from optimization.matrix_exploration import partition
from optimization.exploration_policy import (DEVELOPMENT, Program, actions, coverage, group_mapping,
    plan_edit, regions, region_body, render, initial, view)
from runner.process import save

DIMS = [257,1025,513]
CFG = (32,64,16,128)
ROOT = Program(partition(DIMS,CFG,DIRECT,FRINGE),CFG)
LOOP = FRINGE.replace("T.serial(steps)","T.Pipelined(steps,num_stages=2)")
SLOW = Program(partition(DIMS,CFG,LOOP,LOOP),CFG)


def proposal(body,axis="SOURCE"):
    return dict(launch=axis,body=body,hypothesis="measure the change")


class TestExploration(unittest.TestCase):
    def test_main_repair(self):
        seen = {SLOW.identity}
        after,meta = plan_edit("tail",DIMS,SLOW,proposal(DIRECT,"MAIN"),seen,main_only=True)
        self.assertEqual(ast.dump(regions(after.body).orelse[0]),ast.dump(regions(SLOW.body).orelse[0]))
        self.assertTrue(meta["structural"])
        for text in (LOOP,DIRECT.replace("T.copy(B","T.copy(A"),DIRECT.replace("steps","steps-1")):
            with self.assertRaises(ValueError):
                plan_edit("tail",DIMS,SLOW,proposal(text,"MAIN"),seen,main_only=True)
        with self.assertRaises(ValueError):
            coverage(ROOT.body.replace("steps","steps - 1",1))

    def test_group_bijection(self):
        order = group_mapping([4096,512,4096],(128,128,16,256),4)
        self.assertEqual(order[:4],[(0,i) for i in range(4)])
        self.assertEqual(len(set(order)),128)
        with self.assertRaises(ValueError):
            group_mapping(DIMS,CFG,2)

    def test_blind_request_is_invariant(self):
        row = dict(stats=dict(torch=2,vs_base=1.1),phase="timed",observation=dict(kernel_speedup=2),
                   repair="T.copy",opponent="a",proposal=proposal(LOOP))
        def show(arm,r):
            return view("tail",DIMS,SLOW,[r],arm,{SLOW.identity},r["repair"])
        altered = row | dict(stats=dict(torch=.2,vs_base=.1),opponent="b",repair=None)
        self.assertEqual(show("blind",row),show("blind",altered))
        self.assertNotEqual(show("feedback",row),show("feedback",altered))
        self.assertEqual(show("feedback",row)["scope"],"interior")
        self.assertEqual(set(show("feedback",row)["available"]),{"SOURCE"})

    def test_axis_and_origin(self):
        seen = {ROOT.identity}
        choices = actions("tail",DIMS,ROOT,seen)
        self.assertEqual(choices,actions("tail",DIMS,ROOT,seen))
        self.assertNotIn("THREADS",choices)
        b,meta = plan_edit("tail",DIMS,ROOT,proposal("","BK"),seen)
        self.assertEqual(meta["origin"],"controller_parameters")
        self.assertEqual(list(b.cfg),choices["BK"]["config"])
        self.assertFalse(meta["structural"])
        c,meta = plan_edit("tail",DIMS,ROOT,proposal(MANUAL,"BK"),seen)
        self.assertEqual(meta["origin"],"mixed")
        self.assertNotEqual(b.identity,c.identity)
        with self.assertRaises(ValueError):
            plan_edit("tail",DIMS,ROOT,proposal(ROOT.body.replace("ko","idx")),seen)

    def test_layer_probes(self):
        from analysis.body_replay import layer_probe
        from optimization.exploration_policy import resident
        code = """def _resident(M,N,threads):
    def resident(X,G,B,Y):
        with T.Kernel(M,threads=threads) as row:
            data = T.alloc_fragment((N,), 'float32')
            total = T.alloc_fragment((1,), 'float32')
            sq = T.alloc_fragment((N,), 'float32')
            for j in T.Parallel(N):
                if j < N:
                    data[j] = T.Cast('float32',X[row,j])
            T.reduce_sum(data,total,dim=0,clear=True)
            for j in T.Parallel(N):
                data[j] = data[j] - total[0]/T.float32(N)
                sq[j] = data[j]*data[j]
            T.reduce_sum(sq,total,dim=0,clear=True)
            for j in T.Parallel(N):
                Y[row,j] = T.Cast('float16',data[j]*T.rsqrt(total[0]/T.float32(N)+T.float32(1e-5)))
    return resident
def build(*dims,block=256,threads=128):
    cfg = {(2048,8192):(256,128)}.get(dims)
    return tilelang.compile(_resident(*dims,cfg[1]))
"""
        parent = resident(code,(2048,8192))[0]
        for pattern in ("near_constant","cancellation","alternating_sign"):
            self.assertTrue(layer_probe(parent.body,pattern)["exact"])
        with self.assertRaisesRegex(ValueError,"near_constant"):
            plan_edit("layer",(2048,8192),parent,proposal(parent.body.replace("1e-05","1e-03")),set())
        child = Program(parent.body,(256,))
        new = render("layer",code,(2048,8192),child)
        self.assertIn("if dims == (2048, 8192)",new)
        self.assertIn("return tilelang.compile(_resident(*dims,cfg[1]))",new)

    def test_profile_binding(self):
        meta = dict(baseline_sha256="s",shape_id="M04",worker=dict(input_sha256="i"))
        facts = dict(device="pci",shape_id="M04",shape=DIMS,input_sha256="i",
                     source_candidate_id="c",observations=[])
        def verify(f):
            return engine.validate_profile(meta,f,dict(sha256="s"),"pci","c","M04",DIMS)
        self.assertIsNone(verify(facts))
        for k in ("device","shape_id","shape","input_sha256","source_candidate_id"):
            with self.assertRaises(ValueError):
                verify(facts|{k:"wrong"})

    def test_thresholds(self):
        timed = dict(phase="timed",model_calls=1,compilations=1,challenges=1,structural=True,origin="model_source")
        rows = {(key,arm):[timed.copy() for _ in range(3)] for key in DEVELOPMENT for arm in ("blind","feedback")}
        self.assertTrue(summarize(rows)["development_pass"])
        for arm in ("blind","feedback"):
            for row in rows["layer",arm]:
                row.update(origin="controller_parameters",structural=False)
        self.assertFalse(summarize(rows)["development_pass"])
        rows["tail","blind"][1]["profiles"] = [1,2]
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_resume_three_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            release = folder/"release.json"
            save(release,{})
            entry = dict(final="A",expected={"M04":"g0"})
            t = SimpleNamespace(task="matmul_v1",target="M04",g0="g0",dims={"M04":DIMS},
                                state={"candidates":{}},base={"shape_spec":"spec"},store=Mock())
            t.store.apply.side_effect = [SimpleNamespace(id="B"),SimpleNamespace(id="C")]
            t.store.apply.return_value.id = "X"
            calls = []
            def ask(work,payload,*args,**kwargs):
                if payload["round"]==2 and len(calls)==1:
                    calls.append("pause")
                    raise InterruptedError()
                calls.append(payload["round"])
                value = [proposal(SLOW.body),proposal("","BK"),proposal(ROOT.body)][payload["round"]-1]
                save(work/"request.json",payload)
                save(work/"response.json",value)
                save(work/"request-state.json",dict(status="parsed",request_sha256=engine.receipt(
                     work/"request.json")["sha256"],response_sha256=engine.receipt(work/"response.json")["sha256"]))
                return value
            def fake(t,key,work,row,candidate,graphs):
                cid = row["candidate"]
                save(work/"test.json",{})
                row.update(phase="timed",correct=True,stats=dict(torch=1.,vs_base=.9,iqr=.01),
                           graph=cid,compilations=1,challenges=1,evaluation=engine.receipt(work/"test.json"))
                graphs[cid] = {"M04":cid}
            g = dict(calls=[dict(grid=[17,9,1],block=[128,1,1],shared=0)],workspace=[])
            def invoke():
                return engine.run(release,"tail","blind",folder/"run")
            with patch.multiple(engine,context=Mock(return_value=(t,entry,"pass\n",ROOT)),
                    verify_assigned_device=Mock(return_value={}),bind=Mock(),graph=Mock(return_value=g),
                    request=ask,measure=fake,render=Mock(return_value="x=0\n")):
                with self.assertRaises(InterruptedError):
                    invoke()
                result = invoke()
                self.assertEqual(invoke(),result)
                self.assertEqual(calls,[1,"pause",2,3])
                self.assertEqual(result["final"],"A")
                second = engine.read(folder/"run/turn-2/turn.json")
                self.assertEqual((second["parent"],second["opponent"]),("B","A"))
                save(folder/"run/turn-1/response.json",{})
                with self.assertRaises(ValueError):
                    invoke()
