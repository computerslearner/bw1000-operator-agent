import unittest
from runner.evaluate import validate_candidate


class EvaluationBoundaryTests(unittest.TestCase):
    def test_rejects_reference_and_other_project_paths(self):
        for source in ("tasks/add_relu_fp32_v1/reference.py", "/etc/passwd",
                       "../other/kernel.py"):
            with self.subTest(source=source):
                with self.assertRaises(ValueError):
                    validate_candidate(source, fixture=False)

    def test_fixtures_require_explicit_label(self):
        with self.assertRaises(ValueError):
            validate_candidate("tests/fixtures/missing_tail.py", fixture=False)
        path = validate_candidate("tests/fixtures/missing_tail.py", fixture=True)
        self.assertEqual(path.name, "missing_tail.py")
