import importlib.util
from pathlib import Path
import unittest
import sys
import torch

p = Path(__file__).resolve().parents[1] / 'results/learning/11_v2_f32/tolerance-calibration/validation/summarize_calibration.py'
spec = importlib.util.spec_from_file_location('calibration_summary_test', p)
summary = importlib.util.module_from_spec(spec)
before_import_path = list(sys.path)
spec.loader.exec_module(summary)


class ArchiveGenerationTests(unittest.TestCase):
    def test_import_preserves_existing_discovery_path_priority(self):
        if str(summary.PROJECT) in before_import_path:
            self.assertEqual(sys.path, before_import_path)

    def test_signed_zero_generation_difference_is_explicit(self):
        a, b = torch.tensor([0., 1.]), torch.tensor([-0., 1.])
        self.assertEqual(summary.compare_generated_input(a, b), 1)

    def test_one_ulp_numeric_change_is_rejected(self):
        a = torch.ones(2)
        b = a.clone(); b[0] = torch.nextafter(b[0], torch.tensor(2.))
        with self.assertRaises(AssertionError): summary.compare_generated_input(a, b)

    def test_generation_diagnostic_does_not_relax_input_protection(self):
        from operator_bench.calibrate_weekly import _equal
        a, b = torch.tensor([0.]), torch.tensor([-0.])
        self.assertFalse(_equal(a, b))
        self.assertEqual(summary.compare_generated_input(a, a), 0)


if __name__ == '__main__': unittest.main()
