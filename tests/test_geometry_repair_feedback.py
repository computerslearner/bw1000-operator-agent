import unittest
from unittest.mock import patch
from agent.generation_diagnostics import add_geometry_observation
from agent.generation_evidence import ref, read
from runner.contract import ROOT

class GeometryFeedbackTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "configs/matmul_bias_silu_geometry_feedback_v1.json"
        self.spec = read(path)
        self.cfg = {"geometry_sha256": ref(path)["sha256"]}
        self.state = {"task": self.spec["task"], "validation_pci": self.spec["device"]}
        self.pci = patch("runner.device.assigned_pci_bus_id", return_value=self.spec["device"])
        self.pci.start()
        self.addCleanup(self.pci.stop)

    def test_only_matching_public_failure_gets_width_evidence(self):
        for kind in ("unpublished", "public_residual_rounding"):
            f = {"visible_counterexample": {"kind":kind,"points":[{"check":{"status":"numeric_fail"}}]}}
            add_geometry_observation(f,self.state,self.cfg)
            self.assertNotIn("repair_observation",f)
        f = {"visible_counterexample":{"kind":"public_projection","points":[{"check":{"status":"numeric_fail"}}]}}
        add_geometry_observation(f,self.state,self.cfg)
        evidence = f["repair_observation"]
        self.assertEqual(evidence["width_to_groups_depth"],self.spec["width_anchors"])
        self.assertNotIn("evidence_sha256",evidence)
        self.assertEqual(evidence["width_neighbour_hits"],[11,12])

    def test_compiler_failure_before_validation_uses_live_binding(self):
        f = {"compiler_diagnostics":["StructuralEqual rejected two indices"]}
        add_geometry_observation(f,{"task":self.spec["task"]},self.cfg)
        self.assertEqual(set(f["repair_observation"]),{"layout_observation"})

    def test_non_numeric_public_failure_excludes_reduction_hint(self):
        for status in ("source_error","shape_mismatch","input_mutated"):
            f={"visible_counterexample":{"kind":"public_projection","points":[{"check":{"status":status}}]}}
            add_geometry_observation(f,self.state,self.cfg)
            self.assertNotIn("repair_observation",f)

    def test_mismatch_and_stale_spec(self):
        f={"visible_counterexample":{"kind":"public_projection","points":[{"check":{"status":"numeric_fail"}}]}}
        with self.assertRaisesRegex(ValueError,"binding changed"):
            add_geometry_observation(f,self.state,{"geometry_sha256":"0"*64})
        add_geometry_observation(f,dict(self.state,validation_pci="different"),self.cfg)
        self.assertNotIn("repair_observation",f)
        add_geometry_observation(f,dict(self.state,task="matmul_v1"),{})
        self.assertNotIn("repair_observation",f)
