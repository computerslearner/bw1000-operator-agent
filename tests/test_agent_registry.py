import copy
import tempfile
import unittest
from pathlib import Path

from agent.registry import Registry, validate_decision


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "kernels/hcu").mkdir(parents=True)
        (self.root / "kernels/hcu/a.py").write_text("def build(): pass")
        self.config = {"schema_version": "agent-search-v1", "task_key": "op02_f32_weekly_v2",
            "baseline_id": "base", "strategies": {"single": {"max_attempts": 3, "fallback": []}},
            "candidates": [{"id": "base", "strategy": "single", "source": "kernels/hcu/a.py",
                            "plan": {"block": 256, "threads": 128}, "parent_id": None, "single_factor": "baseline"},
                           {"id": "next", "strategy": "single", "source": "kernels/hcu/a.py",
                            "plan": {"block": 256, "threads": 256}, "parent_id": "base", "single_factor": "threads"}]}

    def test_registry_binds_source_and_parent_then_removes_tested_candidates(self):
        registry = Registry(self.config, self.root)
        self.assertEqual(registry.available([]), ["base"])
        self.assertEqual(registry.available([{"candidate_id": "base", "correct": True}]), ["next"])
        self.assertEqual(len(registry.candidates["base"]["source_sha256"]), 64)

    def test_path_escape_duplicate_and_multiple_parameter_changes_are_rejected(self):
        for mutation in ("path", "duplicate", "multi", "parent"):
            config = copy.deepcopy(self.config)
            if mutation == "path": config["candidates"][1]["source"] = "../a.py"
            if mutation == "duplicate": config["candidates"][1]["plan"]["threads"] = 128
            if mutation == "multi": config["candidates"][1]["plan"]["block"] = 512
            if mutation == "parent": config["candidates"][1]["parent_id"] = "next"
            with self.assertRaises(ValueError): Registry(config, self.root)

    def test_modified_source_cannot_execute_under_registered_hash(self):
        registry = Registry(self.config, self.root)
        (self.root / "kernels/hcu/a.py").write_text("changed")
        with self.assertRaises(ValueError): registry.verify_source("base")

    def test_model_must_reference_existing_evidence_and_only_allowed_candidate(self):
        decision = {"action": "evaluate", "candidate_id": "next", "reason": "test threads",
                    "hypotheses": [{"claim": "might improve", "evidence": ["fact1"], "alternative": "may add reduction work"}],
                    "expected_observation": "lower wall", "falsification": "higher wall", "uncertainty": "unknown"}
        validate_decision(decision, ["next"], {"base"}, {"fact1"}, False)
        for key, value in (("candidate_id", "base"), ("action", "shell")):
            wrong = {**decision, key: value}
            with self.assertRaises(ValueError): validate_decision(wrong, ["next"], {"base"}, {"fact1"}, False)
        with self.assertRaises(ValueError): validate_decision(decision, ["next"], {"base"}, set(), False)

    def test_stop_is_legal_and_profile_is_limited_to_tested_candidates(self):
        validate_decision({"action": "stop", "reason": "no evidence"}, [], {"base"}, set(), False)
        profile = {"action": "profile", "candidate_id": "base", "shape_id": "R07", "reason": "inspect"}
        validate_decision(profile, [], {"base"}, set(), True)
        with self.assertRaises(ValueError): validate_decision(profile, [], {"base"}, set(), False)

    def test_hypothesis_claim_and_alternative_must_be_text(self):
        decision={'action':'evaluate','candidate_id':'next','reason':'test',
            'hypotheses':[{'claim':True,'evidence':['fact'],'alternative':'other'}],
            'expected_observation':'lower','falsification':'higher','uncertainty':'unknown'}
        with self.assertRaises(ValueError): validate_decision(decision,['next'],{'base'},{'fact'},False)


if __name__ == "__main__": unittest.main()
