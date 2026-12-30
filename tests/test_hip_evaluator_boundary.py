"""P5 evaluator boundary tests: registered config isolation, hash determinism, and overlap guard."""
import unittest
from pathlib import Path

from optimization.shape_registry import load_shape_spec, shape_set_digest, task_shapes, validate_shape_set
from runner.task_registry import get_task_adapter


class EvaluatorBoundaryTests(unittest.TestCase):
    def test_unregistered_shape_config_is_rejected(self):
        adapter = get_task_adapter("reduce_sum_v1")
        with self.assertRaisesRegex(ValueError, "registered project config"):
            adapter._shape_spec_path("configs/not_registered_fake.json")
        with self.assertRaisesRegex(ValueError, "registered project config"):
            adapter._shape_spec_path(str(Path.home() / "outside.json"))

    def test_contract_hash_changes_with_shape_spec_and_stays_deterministic(self):
        adapter = get_task_adapter("reduce_sum_v1")
        h_dev_1 = adapter.contract_hash("configs/thesis_dev_v2_shapes.json")
        h_dev_2 = adapter.contract_hash("configs/thesis_dev_v2_shapes.json")
        h_chk = adapter.contract_hash("configs/hip_generalization_development_check_v1.json")
        self.assertEqual(h_dev_1, h_dev_2)
        self.assertNotEqual(h_dev_1, h_chk)

    def test_dev_check_shapes_are_disjoint_from_main_and_holdout(self):
        dev = {tuple(r["values"]) for r in task_shapes("reduce_sum_v1", spec=load_shape_spec("configs/thesis_dev_v2_shapes.json"))}
        hold = {tuple(r["values"]) for r in task_shapes("reduce_sum_v1", spec=load_shape_spec("configs/hip_v7_formal_holdout_v1.json"))}
        chk_spec = load_shape_spec("configs/hip_generalization_development_check_v1.json")
        chk = {tuple(r["values"]) for r in task_shapes("reduce_sum_v1", spec=chk_spec)}
        self.assertEqual(len(chk), 3)
        self.assertFalse(chk & (dev | hold))
        self.assertEqual(len(shape_set_digest(chk_spec)), 64)

    def test_missing_task_in_shape_spec_is_rejected(self):
        adapter = get_task_adapter("matmul_v1")
        with self.assertRaisesRegex(ValueError, "no entry for this task"):
            adapter.contract_hash("configs/hip_generalization_development_check_v1.json")

    def test_validate_shape_set_rejects_unknown_version(self):
        with self.assertRaisesRegex(ValueError, "unsupported shape specification version"):
            validate_shape_set({"spec_version": "fake-v99", "tasks": []})


if __name__ == "__main__":
    unittest.main()
