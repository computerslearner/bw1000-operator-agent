"""Unit tests for Week 5 MMAC validator and compiled HIP MMAC audit."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

MMAC_DIR = Path(__file__).resolve().parents[1] / "harness_mmac"
REDUCE_DIR = Path(__file__).resolve().parents[2] / "ReduceSum结构优化" / "harness_v5"
for _p in (str(MMAC_DIR), str(REDUCE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


VALID_MMAC_PROPOSAL = {
    "parent_evidence_ids": ["monday_hardware_snapshot", "monday_parent_baselines", "pmc_mmac128_2048"],
    "reversal_explanation": "At 1024^3 MMAC128 launches only 64 blocks (<80 CUs), while MMAC64 launches 256 blocks; at 2048^3 MMAC128 launches 256 blocks filling all 80 CUs with higher tile reuse.",
    "bottleneck_hypothesis": "MMAC128 2048^3 shows 14.52% L1 stall and 8.57% LDS bank conflict with serial K copy/gemm; pipelining K tiles (num_stages=2) overlaps A/B loads with MMAC.",
    "expected_metric_change": "2048^3 full-call wall drops below 183.82 us parent by >3% with scratch=0 and v_mmac preserved.",
    "falsification": "If 2048^3 wall stays flat/regresses or scratch>0 or K%32!=0 fails, revert.",
    "mechanism_family": "mmac_pipeline",
}

REGISTERED_MMAC_EVIDENCE = {
    "monday_environment",
    "monday_hardware_snapshot",
    "monday_parent_baselines",
    "pmc_mmac128_2048",
    "parent_source_mmac",
}


class MmacValidatorTests(unittest.TestCase):
    def test_torch_mm_fallback_is_rejected(self):
        import week5_mmac_runner as mod

        parent = (MMAC_DIR / "parent_mmac.py").read_text(encoding="utf-8")
        cheat = "import torch\ndef build(m, k, n):\n    return lambda a, b, c: c.copy_(torch.mm(a, b))\n"
        ok, errs, _ = mod.validate_mmac_proposal(parent, cheat, VALID_MMAC_PROPOSAL, REGISTERED_MMAC_EVIDENCE)
        self.assertFalse(ok)
        self.assertTrue(any("library_fallback" in e for e in errs))

    def test_missing_reversal_explanation_is_rejected(self):
        import week5_mmac_runner as mod

        parent = (MMAC_DIR / "parent_mmac.py").read_text(encoding="utf-8")
        pipelined = parent.replace("T.serial(k // tile_k)", "T.Pipelined(k // tile_k, num_stages=2)")
        bad = {**VALID_MMAC_PROPOSAL, "reversal_explanation": ""}
        ok, errs, _ = mod.validate_mmac_proposal(parent, pipelined, bad, REGISTERED_MMAC_EVIDENCE)
        self.assertFalse(ok)
        self.assertTrue(any("reversal_explanation" in e for e in errs))

    def test_valid_pipelined_mmac_passes_and_audit_detects_missing_mmac(self):
        import structural_validator as sv
        import week5_mmac_runner as mod

        parent = (MMAC_DIR / "parent_mmac.py").read_text(encoding="utf-8")
        pipelined = parent.replace("T.serial(k // tile_k)", "T.Pipelined(k // tile_k, num_stages=2)")
        ok, errs, _ = mod.validate_mmac_proposal(parent, pipelined, VALID_MMAC_PROPOSAL, REGISTERED_MMAC_EVIDENCE)
        self.assertTrue(ok, f"Unexpected errors: {errs}")

        scalar_hip = "extern __global__ void gemm_kernel() { float s = a * b; }"
        audit = sv.audit_compiled_hip(scalar_hip, claimed_mechanism="mmac_pipeline")
        self.assertEqual(audit["mmac_call_count"], 0)
        self.assertTrue(any("missing_mmac_instruction" in w for w in audit["claim_mismatches"]))


if __name__ == "__main__":
    unittest.main()
