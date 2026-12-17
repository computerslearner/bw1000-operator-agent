import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from agent.formal_adaptive04 import canonical, offline


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/formal_adaptive04.json"
EVIDENCE = ROOT / "流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2"


class FormalAdaptive04PlanTests(unittest.TestCase):
    def test_prepare_binds_source_registry_and_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            result = offline(CONFIG, EVIDENCE, Path(temp) / "formal")
            plan = json.loads((Path(temp) / "formal/plan.json").read_text(encoding="utf-8"))
            expected = hashlib.sha256(canonical(json.loads(CONFIG.read_text(encoding="utf-8"))["source_registry"]).encode()).hexdigest()
            self.assertEqual(plan["source_registry_sha256"], expected)
            self.assertEqual(result["source_registry_sha256"], expected)
            self.assertEqual(plan["source_registry"], json.loads(CONFIG.read_text(encoding="utf-8"))["source_registry"])

    def test_registered_shapes_and_no_holdout_are_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            result = offline(CONFIG, EVIDENCE, Path(temp) / "formal")
            self.assertFalse(result["checks"]["hidden_holdout"])
            self.assertFalse(result["checks"]["mentor_sealed_set"])
            self.assertEqual(result["checks"]["case_count"], 3)


if __name__ == "__main__":
    unittest.main()
