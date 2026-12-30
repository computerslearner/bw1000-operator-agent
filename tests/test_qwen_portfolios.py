import tempfile
import unittest
from pathlib import Path

from optimization.hip_multishape import (
    HIPLaunchSpec, HIPRegimeVariant, initialize_portfolio_from_generated_hip, register_portfolio_bundle,
)
from scripts.qwen_portfolios import (
    SPEC, CandidateStore, build_task_abi_contract, copy_from, inspect, rebuild, task_list,
)


class SourceBankTests(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len(task_list()), 10)

    def test_rebuild_routes_without_importing_candidate(self):
        task = "reduce_sum_v1"
        abi = build_task_abi_contract(task, shape_spec=SPEC)
        var = HIPRegimeVariant("__default__", "// Offline byte fixture",
                               HIPLaunchSpec("row", (64, 1, 1), ("M", "1", "1")), "test")
        p = initialize_portfolio_from_generated_hip(task, abi, var, shape_spec=SPEC)
        with tempfile.TemporaryDirectory() as tmp:
            src = CandidateStore(Path(tmp) / "a")
            dest = CandidateStore(Path(tmp) / "b")
            bundle = register_portfolio_bundle(src, p, shape_spec=SPEC)
            copy_from(src, dest, task, bundle.id)
            data = inspect(dest, task, bundle.id)
            self.assertEqual(len(data["routes"]), 12)
            self.assertEqual(data["routes"]["H01"]["regime"], "__default__")
            with self.assertRaises(ValueError):
                rebuild(dest, "rmsnorm_v1", bundle.id)
            f = dest.directory / bundle.id / "source/kernels/__default__.hip"
            f.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                inspect(dest, task, bundle.id)
