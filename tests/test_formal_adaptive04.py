import hashlib
import json
import tempfile
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.formal_adaptive04 import _apply_candidate, canonical, offline
from analysis.controller_failure_analysis import classify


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

    def test_candidate_adapter_uses_stable_study_search_signature(self):
        old = types.ModuleType("agent.study_search")
        old.apply = lambda t, parent, src, text: "old-id"
        trial = types.SimpleNamespace(base={"shape_spec": {"dims": [2048, 4096]}})
        with patch.dict(sys.modules, {"agent.study_search": old}):
            self.assertEqual(_apply_candidate(trial, "p", "s", "c", shape_spec=trial.base["shape_spec"]), "old-id")

        new = types.ModuleType("agent.study_search")
        seen = {}
        def apply_new(t, parent, src, text, *, shape_spec):
            seen["shape_spec"] = shape_spec
            return types.SimpleNamespace(id="new-id")
        new.apply = apply_new
        with patch.dict(sys.modules, {"agent.study_search": new}):
            self.assertEqual(_apply_candidate(trial, "p", "s", "c", shape_spec=trial.base["shape_spec"]), "new-id")
        self.assertEqual(seen["shape_spec"], trial.base["shape_spec"])
        with patch.dict(sys.modules, {"agent.study_search": old}):
            with self.assertRaisesRegex(ValueError, "shape_spec mismatch"):
                _apply_candidate(trial, "p", "s", "c", shape_spec={"dims": [1, 1]})

    def test_controller_failure_classification_preserves_rejection_types(self):
        self.assertEqual(classify("TypeError: apply() got an unexpected keyword argument 'shape_spec'"),
                         "controller_source_candidate_binding_api")
        self.assertEqual(classify("ValueError: local edit must uniquely match current kernel body"),
                         "model_invalid_edit_rejected_by_controller")
        self.assertEqual(classify("ValueError: unsupported TileLang API: import_source"),
                         "model_unsupported_api_rejected_by_controller")


if __name__ == "__main__":
    unittest.main()
