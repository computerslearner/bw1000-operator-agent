import json
import tempfile
import unittest
from pathlib import Path

from agent import generation
from analysis.device_resources import resources
from optimization.jobs import device_slot
from runner.task_registry import get_task_adapter


class StudyTests(unittest.TestCase):
    def test_all_thesis_generation_contracts_use_a_different_example(self):
        tasks = [key for key in generation.EXAMPLES if "weekly" not in key]
        self.assertEqual(len(tasks), 8)
        for key in tasks:
            adapter = get_task_adapter(key)
            prompt = generation.context(adapter)
            self.assertNotEqual(prompt["example_path"], adapter.default_source)
            self.assertEqual(tuple(prompt["input_order"]), adapter.task.input_names)
            self.assertEqual(len(prompt["shapes"]), 8)
            self.assertEqual(prompt["output_dtype"], adapter.task.output_dtype)

    def test_exported_workspace_lifetime_is_bound_to_launch_arguments(self):
        def launch(args):
            return {"args":args,"symbol":"test","grid":[1,1,1],"block":[64,1,1],"shared":0}
        case = {"io":[1,2],"graph":{"calls":[launch([0,2]),launch([2,3]),launch([3,1])],
                                    "workspace":[[[4],"float32"],[[8],"float16"]]}}
        value = resources(case)
        self.assertEqual(value["launch_count"],3)
        self.assertEqual(value["first_to_last_use_peak_bytes"],32)
        self.assertEqual(value["workspace"][1]["last_launch"],2)

    def test_waiting_device_lock_really_excludes_other_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/".lock"
            with device_slot(path,wait_seconds=2):
                with self.assertRaises(RuntimeError), device_slot(path):
                    self.fail("device was allocated twice")
            with device_slot(path):
                pass


    def test_f0_device_equivalence_is_bound_to_both_compiled_packages(self):
        from analysis.study_costs import audit_f0_history
        from agent.source_scoring import receipt
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            def write(name, value):
                path = work / name
                path.write_text(json.dumps(value))
                return receipt(path)
            cases = {"s": {"graph": ["same"]}}
            change = {"parent_id": "p", "comparison_id": "p", "shapes": 1,
                      "changed_shapes": [], "equivalent_to": "p"}
            visible = {"compile": "passed", "correctness": "passed",
                       "device_change": dict(change), "outcome": "equivalent_device_code"}
            event = {"kind": "patch_result", "candidate_id": "c", "result": visible}
            evaluation = write("eval.json", {"compile": {"status": "passed"}, "correctness": {"status": "passed"}})
            campaign = {"candidates": {"c": {"manifest": "c-src", "introduced_by": tmp, "evaluation": evaluation},
                                       "p": {"manifest": "p-src"}}}
            change["comparison_package"] = write("parent.json", {"manifest": "p-src", "cases": cases})
            change["child_package"] = write("child.json", {"manifest": "c-src", "cases": cases})
            write("device-change.json", change)
            self.assertEqual(len(audit_f0_history(campaign, [event])), 1)
            for extra in ({"screen_gate": "keep"}, {"paired_timing": 1.1}, {"outcome": "keep_baseline"}):
                with self.assertRaises(ValueError):
                    audit_f0_history(campaign, [{**event, "result": {**visible, **extra}}])
            change["child_package"] = write("child.json", {"manifest": "c-src", "cases": {"s": {"graph": ["changed"]}}})
            write("device-change.json", change)
            with self.assertRaisesRegex(ValueError, "identical exported"):
                audit_f0_history(campaign, [event])

    def test_search_cost_counts_shared_budget_prefix_only_once(self):
        from analysis.study_costs import search_costs
        from runner.observation import digest
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            trajectory = folder / "search.json"
            attempts = [{"attempt_wall_seconds":2.0,"wall_geomean_us":3.0,"candidate_id":"candidate","plan":{}},
                        {"attempt_wall_seconds":5.0,"status":"failed"}]
            trajectory.write_text(json.dumps({"attempts":attempts}))
            base = {"task":"test","method":"grid","seed":17,"liveness":True,
                    "trajectory":str(trajectory),"trajectory_sha256":digest(trajectory)}
            rows = [{**base,"budget":1,"attempts":1,"exhausted":False,"failures":0,"attempt_seconds":2.0},
                    {**base,"budget":4,"attempts":2,"exhausted":True,"failures":1,"attempt_seconds":7.0}]
            (folder / "search_matrix.json").write_text(json.dumps({"rows":rows}))
            costs = search_costs(folder)
            self.assertEqual(costs["physical_attempts"],2)
            self.assertEqual(costs["physical_attempt_seconds"],7.0)
            self.assertEqual(costs["prefixes"][-1]["curve"][-1]["best"]["candidate_id"],"candidate")
