"""Reconstruct every archived executable byte before admitting a v7 comparison."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from analysis.hip_forge_reference import portfolio
from optimization.hip_multishape import initialize_portfolio_from_generated_hip, synthesize_candidate_files
from optimization.hip_safe_baseline import SPEC, build_safe_portfolio


class Reference(unittest.TestCase):
    def test_byte_identical_archived_bundles_only(self):
        q = build_safe_portfolio("rmsnorm_v1")
        v = replace(q.variants["__default__"], primitive_id="generated")
        p = initialize_portfolio_from_generated_hip(q.task_key, q.abi, v, shape_spec=SPEC)
        p = p.with_variant(replace(v, regime_id="wide_aligned", round_index=2))
        files = synthesize_candidate_files(p)
        restored = portfolio(SimpleNamespace(files=files), q.task_key)
        self.assertEqual(synthesize_candidate_files(restored), files)
        for name in ("generated.py", "include/hip_shape_abi.h"):
            with self.assertRaises(ValueError):
                portfolio(SimpleNamespace(files={**files, name: files[name] + b"x"}), q.task_key)
        with self.assertRaises(ValueError):
            portfolio(SimpleNamespace(files=files), "softmax_v1")
