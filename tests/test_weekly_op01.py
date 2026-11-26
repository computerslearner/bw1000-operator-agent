import copy
import tempfile
import unittest
from pathlib import Path

import torch

from runner.weekly_op01 import load_contract, prepare_inputs, check_call, check_lifecycle
from runner.timing import benchmark_weekly_pair, weekly_summary


class WeeklyOP01Tests(unittest.TestCase):
    def test_contract_separates_old_task_and_registers_all_shapes(self):
        from runner.contract import evaluation_task
        old_rows, _, old_directory, old_metadata = evaluation_task("add_relu_fp32_v1")
        self.assertEqual(len(old_rows), 24)
        self.assertEqual(old_metadata["task_id"], "add_relu_fp32_v1")
        _, _, new_directory, new_metadata = evaluation_task("op01_f32_weekly_v2", "all")
        self.assertNotEqual(old_directory, new_directory)
        self.assertEqual(new_metadata["task_id"], "OP01")
        with self.assertRaises(ValueError):
            evaluation_task("../unregistered")
        rows, policy = load_contract("all")
        normal = [r for r in rows if r["pattern"] == "uniform"]
        self.assertEqual(len(normal), 16)
        self.assertEqual(sorted({r["N"] for r in normal}),
                         [31, 33, 128, 1003, 1024, 4097, 65536, 1048576])
        self.assertEqual({r["seed"] for r in normal}, {2026, 2027})
        self.assertEqual(policy["tolerance"]["state"], "provisional")
        self.assertEqual(policy["tolerance"]["rtol"], 1e-6)
        dcu, _ = load_contract("dcu")
        self.assertEqual({r["shape_id"] for r in dcu if r["pattern"] == "uniform"},
                         {"A04", "A05"})

    def test_saved_inputs_are_reloaded_and_match_the_cpu_generator(self):
        rows, _ = load_contract("dcu")
        with tempfile.TemporaryDirectory() as tmp:
            first = prepare_inputs(rows, Path(tmp))
            second = prepare_inputs(rows, Path(tmp))
            self.assertEqual(first, second)
            for row in rows:
                payload = torch.load(Path(tmp) / (row["case_id"] + ".pt"), weights_only=True)
                a, b = payload["a"], payload["b"]
                self.assertEqual(a.device.type, "cpu")
                if row["pattern"] == "uniform":
                    generator = torch.Generator(device="cpu").manual_seed(row["seed"])
                    self.assertTrue(torch.equal(a, torch.rand(row["N"], generator=generator) * 2 - 1))
                    self.assertTrue(torch.equal(b, torch.rand(row["N"], generator=generator) * 2 - 1))
                if row["pattern"] == "sign_combo":
                    self.assertTrue(torch.equal(torch.relu(a+b)[:4], torch.tensor([0.,1.,1.,0.])))
            target = Path(tmp) / (rows[0]["case_id"] + ".pt")
            target.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                prepare_inputs(rows, Path(tmp))

    def test_checker_detects_dtype_alias_input_changes_and_wrong_add_relu(self):
        a = torch.tensor([1., -1., 2., -2.])
        b = torch.tensor([-2., 2., -1., 1.])
        good = check_call(lambda x,y: torch.relu(x+y), a, b, atol=1e-6, rtol=1e-6)
        self.assertEqual(good["status"], "provisional_pass")
        self.assertEqual(good["bad_element_count"], 0)
        wrong = check_call(lambda x,y: torch.relu(x)+torch.relu(y), a, b, atol=1e-6, rtol=1e-6)
        self.assertEqual(wrong["status"], "numeric_fail")
        self.assertGreater(wrong["bad_element_count"], 0)
        for function in (lambda x,y: torch.relu(x+y).half(), lambda x,y:x):
            self.assertEqual(check_call(function, a, b, atol=1e-6, rtol=1e-6)["status"], "interface_fail")
        def mutate(x,y):
            output=torch.relu(x+y)
            x[0]=-0.0
            return output
        result=check_call(mutate, torch.zeros(4), torch.ones(4), atol=1e-6, rtol=1e-6)
        self.assertEqual(result["reason"], "input_modified")

    def test_lifecycle_rejects_overwritten_output_and_stale_address_cache(self):
        a, b = torch.ones(8), torch.full((8,), 2.)
        self.assertEqual(check_lifecycle(lambda x,y: torch.relu(x+y),a,b,atol=1e-6,rtol=1e-6)["status"],
                         "provisional_pass")
        shared = torch.empty_like(a)
        def reuse(x,y):
            shared.copy_(torch.relu(x+y))
            return shared
        stale = torch.relu(a+b)
        for function in (reuse, lambda x,y:stale):
            self.assertNotEqual(check_lifecycle(function,a,b,atol=1e-6,rtol=1e-6)["status"],
                                "provisional_pass")

    def test_timing_saves_exact_protocol_samples_and_nearest_rank_p90(self):
        self.assertEqual(weekly_summary(list(range(1,11)))["p90_us"],9)
        calls={"reference":0,"candidate":0}
        def function(name):
            def call():calls[name]+=1
            return call
        class Event:
            def record(self,stream=None):pass
            def synchronize(self):pass
            def elapsed_time(self,other):return 0.002
        ticks=iter(range(0,1000000000,1000000))
        result=benchmark_weekly_pair(function("reference"),function("candidate"),
             synchronize=lambda:None,event_factory=Event,stream=None,clock_ns=lambda:next(ticks))
        self.assertEqual(len(result["samples"]),330)
        self.assertEqual(calls,{"reference":1020,"candidate":1020})
        for name in calls:
            self.assertEqual(len(result[name]["event_single_us"]["samples_us"]),150)
            self.assertEqual(len(result[name]["wall_group_mean_us"]["samples_us"]),15)
            self.assertEqual(result[name]["wall_group_mean_us"]["median_us"],20.)
        repeated=benchmark_weekly_pair(lambda:None,lambda:None,synchronize=lambda:None,
             event_factory=Event,stream=None,clock_ns=lambda:next(ticks))
        self.assertEqual(result["schedule"],repeated["schedule"])


if __name__ == "__main__":
    unittest.main()
