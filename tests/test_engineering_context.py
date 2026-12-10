import json
import tempfile
import unittest
import io
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from runner import engineering
from runner.contract import hash_files
from runner.observation import digest
from agent.profile_comparison import kernel_sum_median


class EngineeringContextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.addCleanup(patch.stopall)
        patch.object(engineering, "ROOT", self.root).start()
        patch("runner.contract.ROOT", self.root).start()
        directory = self.root / "tasks/example"
        directory.mkdir(parents=True)
        self.task = SimpleNamespace(key="example", dimensions=("M", "N"), directory=directory)
        self.original = [{"shape_id": "D01", "M": 2, "N": 3}]
        self.write(directory / "cases.json", {"shapes": self.original})
        self.write(directory / "tolerance_record.json", {"version": "v1", "atol": .001, "rtol": .002})
        (directory / "reference.py").write_text("# reference")
        folder = self.root / "results/engineering"
        folder.mkdir(parents=True)
        self.catalog = folder / "comparisons.json"
        self.write(self.catalog, {"tasks": {"example": {
            "axes": ["M", "N"], "oracle": digest(directory / "reference.py"), "contract": "v1",
            "tolerance": {"atol": .001, "rtol": .002}, "rows": {"2x3": {}, "7x11": {}}}}})
        self.release = folder / "release.json"
        name = str(self.catalog.relative_to(self.root))
        self.write(self.release, {"contracts": {"example": {"shape_comparisons": name}},
                                  "files": {name: digest(self.catalog)}})
        self.path = folder / "context.json"

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value))

    def test_supplement_preserves_registered_contract_bytes_and_shape_ids(self):
        before = hash_files(list(self.task.directory.iterdir()))
        ref = engineering.create(self.task, self.release, self.path)
        shapes = engineering.shapes(self.task, ref)
        self.assertEqual(shapes[0], self.original[0])
        self.assertEqual((shapes[1]["M"], shapes[1]["N"]), (7, 11))
        self.assertEqual(engineering.shapes(self.task), self.original)
        self.assertEqual(hash_files(list(self.task.directory.iterdir())), before)

    def test_rehashed_unregistered_geometry_is_rejected(self):
        ref = engineering.create(self.task, self.release, self.path)
        value = json.loads(self.path.read_bytes())
        value["shapes"][1]["N"] = 12
        self.write(self.path, value)
        with self.assertRaisesRegex(ValueError, "shapes differ"):
            engineering.load(self.task, {**ref, "sha256": digest(self.path)})

    def test_changed_contract_is_rejected(self):
        ref = engineering.create(self.task, self.release, self.path)
        (self.task.directory / "reference.py").write_text("# different precision")
        with self.assertRaisesRegex(ValueError, "different task"):
            engineering.load(self.task, ref)

    def test_changed_release_is_rejected(self):
        ref = engineering.create(self.task, self.release, self.path)
        self.release.write_text("{}")
        with self.assertRaisesRegex(ValueError, "release changed"):
            engineering.load(self.task, ref)

    def test_multikernel_median_uses_complete_calls(self):
        analysis = {"profiled_calls": 3, "observed_launch_sequence": [{}, {}],
                    "kernel_timing": {"samples_us": [1, 100, 100, 1, 100, 100]}}
        self.assertEqual(kernel_sum_median(analysis), 101)
        analysis["kernel_timing"]["samples_us"].pop()
        with self.assertRaises(ValueError):
            kernel_sum_median(analysis)

    def test_container_bindings_reach_the_executed_command(self):
        from optimization import device_worker
        command = ["docker", "run", "--rm"]
        def bind(source, target):
            command.extend(["--mount", str(source), str(target)])
        with patch.object(device_worker, "container_base", return_value=(command, bind)):
            with patch.object(device_worker, "RUNTIME", ("runner",)):
                executed, _ = device_worker.container(self.root / "job")
        self.assertNotIn("--rm", executed)
        self.assertIn(str(device_worker.ROOT / "runner"), executed)

    def test_unknown_regression_cannot_change_a_registered_task(self):
        ref = engineering.create(self.task, self.release, self.path, regressions=["projection_affine_59007"])
        with self.assertRaisesRegex(ValueError, "unknown engineering regression"):
            engineering.load(self.task, ref)

    def test_shared_model_admission_uses_the_service_lock_without_waiters(self):
        from optimization import study_runtime
        metrics = (b'vllm:num_requests_running{engine="0"} 1.0\n'
                   b'vllm:num_requests_waiting{engine="0"} 0.0\n')
        self.assertFalse(study_runtime.idle_metrics(metrics.decode()))
        with patch.object(study_runtime, "device_slot", return_value=nullcontext()) as guard:
            with patch("runner.contract.ROOT", self.root):
                with patch.object(study_runtime.urllib.request, "urlopen", return_value=io.BytesIO(metrics)):
                    with study_runtime.model_slot(self.root, {"model": {"base_url": "http://localhost:8003/v1"}},
                            time.monotonic() + 5, "search", admission_policy="one_request_when_no_waiters"):
                        pass
        self.assertIn("source_generation", str(guard.call_args.args[0]))
        data = json.loads((self.root / "search.progress.json").read_bytes())
        self.assertEqual(data["admission_policy"], "one_request_when_no_waiters")
        self.assertEqual(data["request_counts"]["vllm:num_requests_waiting"], 0)

    def test_python_entry_uses_the_cli_default_budget(self):
        from agent import engineering_campaign
        catalog = {"tasks": {"example": {"targets": [{"shape": [2, 3], "campaign_shape_id": "D01",
                    "backend": "candidate"}], "engineering_evaluation": {}}}}
        with patch("agent.release_targets.targets", return_value=catalog):
            with patch.object(engineering_campaign, "bound", return_value=self.release):
                with patch.object(engineering_campaign.campaign, "start", return_value={}) as start:
                    with patch.object(engineering_campaign.campaign, "location", return_value=self.root):
                        with patch.object(engineering_campaign, "freeze"):
                            engineering_campaign.start("trial", "example", [2, 3], release=self.release)
        self.assertEqual(start.call_args.kwargs["limits"],
                         {"model": 2, "patch": 2, "profile": 1, "pair": 8, "wall": 1800})


if __name__ == "__main__":
    unittest.main()
