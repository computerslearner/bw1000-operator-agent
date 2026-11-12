import copy
import json
import unittest
from pathlib import Path

from runner.contract import validate_contract

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/add_relu_fp32_v1"


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.cases = json.loads((TASK / "cases.json").read_text())
        self.config = json.loads((TASK / "eval_config.json").read_text())

    def test_frozen_development_manifest_has_24_checks(self):
        rows = validate_contract(self.cases, self.config)
        self.assertEqual(len(rows), 24)
        self.assertEqual(sum(r["pattern"] == "random" for r in rows), 6)

    def test_rejects_empty_cases_final_split_and_boolean_seed(self):
        for change in ({"cases": []}, {"split": "final"},
                       {"cases": [{"N": 1003, "seeds": [True]}]}):
            bad = copy.deepcopy(self.cases)
            bad.update(change)
            with self.assertRaises(ValueError):
                validate_contract(bad, self.config)

    def test_rejects_invalid_tolerances_and_timing(self):
        for key, value in (("rtol", -1), ("atol", float("nan"))):
            bad = copy.deepcopy(self.config)
            bad[key] = value
            with self.assertRaises(ValueError):
                validate_contract(self.cases, bad)
        self.config["timing"]["iterations_per_group"] = 0
        with self.assertRaises(ValueError):
            validate_contract(self.cases, self.config)
