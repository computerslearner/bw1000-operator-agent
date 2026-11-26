import tempfile
import unittest
from pathlib import Path

import torch

from runner.weekly_op02 import load_contract, prepare_inputs, check_call, check_lifecycle
from tasks.op02_f32_weekly_v2.reference import make_inputs, reference, validate_inputs


class WeeklyOP02Tests(unittest.TestCase):
    def test_registered_shapes_seeds_scope_and_independent_tolerance(self):
        from runner.contract import evaluation_task
        rows, policy, directory, metadata = evaluation_task("op02_f32_weekly_v2", "all")
        normal = [r for r in rows if r["pattern"] == "uniform"]
        self.assertEqual(len(normal), 16)
        self.assertEqual({(r["M"],r["N"]) for r in normal},
                         {(4,64),(3,33),(2,1003),(128,1024),(1,4097),(128,4097),(4,16384),(256,256)})
        self.assertEqual({r["seed"] for r in normal}, {2026,2027})
        self.assertEqual((policy["tolerance"]["atol"],policy["tolerance"]["rtol"]), (1e-3,1e-5))
        self.assertEqual(policy["tolerance"]["state"], "provisional")
        self.assertEqual(metadata["task_id"], "OP02")
        dcu,_=load_contract("dcu")
        self.assertEqual({r["shape_id"] for r in dcu if r["pattern"]=="uniform"},{"R04","R06"})

    def test_saved_cpu_input_and_special_patterns_follow_specification(self):
        rows,_=load_contract("all")
        with tempfile.TemporaryDirectory() as tmp:
            manifest=prepare_inputs(rows,Path(tmp))
            again=prepare_inputs(rows,Path(tmp))
            self.assertEqual(manifest,again)
            for row in rows:
                x=torch.load(Path(tmp)/(row["case_id"]+".pt"),weights_only=True)["x"]
                self.assertEqual(tuple(x.shape),(row["M"],row["N"]))
                self.assertEqual(x.device.type,"cpu")
                if row["pattern"]=="uniform":
                    generator=torch.Generator(device="cpu").manual_seed(row["seed"])
                    self.assertTrue(torch.equal(x,torch.rand(x.shape,generator=generator)*2-1))
                elif row["pattern"]=="tail_spike":
                    self.assertTrue(torch.equal(reference(x),torch.ones((128,1))))
                    self.assertEqual(int(torch.count_nonzero(x)),128)
                elif row["pattern"]=="cancellation":
                    self.assertTrue(torch.equal(x[0,:4],torch.tensor([10000.,1.,-10000.,1.])))
                    self.assertTrue(torch.equal(reference(x),torch.full((2,1),501.)))
                elif row["pattern"]=="ones":
                    self.assertTrue(torch.equal(reference(x),torch.full((4,1),64.)))

    def test_reference_keeps_dimension_and_rejects_unsupported_inputs(self):
        x=torch.tensor([[1.,2.,3.],[4.,5.,6.]])
        before=x.clone()
        self.assertTrue(torch.equal(reference(x),torch.tensor([[6.],[15.]])))
        self.assertTrue(torch.equal(x,before))
        for bad in (torch.ones(6),torch.ones(2,0),x.half(),torch.ones(2,6)[:,::2],
                    torch.full((2,3),float('nan'))):
            with self.assertRaises(ValueError):validate_inputs(bad)

    def test_checker_rejects_mean_wrong_axis_dtype_and_dropped_tail(self):
        x=torch.zeros((3,33));x[:,-1]=1
        good=lambda t:t.sum(-1,keepdim=True,dtype=torch.float32)
        self.assertEqual(check_call(good,x,atol=1e-3,rtol=1e-5)["status"],"provisional_pass")
        for bad,status in ((lambda t:t.mean(-1,keepdim=True),"numeric_fail"),
                           (lambda t:t.sum(0,keepdim=True),"interface_fail"),
                           (lambda t:t[:,:-1].sum(-1,keepdim=True),"numeric_fail"),
                           (lambda t:t.sum(-1,keepdim=True).half(),"interface_fail")):
            self.assertEqual(check_call(bad,x,atol=1e-3,rtol=1e-5)["status"],status)

    def test_lifecycle_and_input_protection_apply_to_unary_reduction(self):
        x=torch.ones((4,64))
        good=lambda t:t.sum(-1,keepdim=True)
        self.assertEqual(check_lifecycle(good,x,atol=1e-3,rtol=1e-5)["status"],"provisional_pass")
        output=good(x)
        def shared(t):
            output.copy_(good(t))
            return output
        for bad in (shared,lambda t:output):
            self.assertNotEqual(check_lifecycle(bad,x,atol=1e-3,rtol=1e-5)["status"],"provisional_pass")
        def mutate(t):
            out=good(t)
            t[0,0]=2
            return out
        self.assertEqual(check_call(mutate,x,atol=1e-3,rtol=1e-5)["reason"],"input_modified")


if __name__ == "__main__":
    unittest.main()
