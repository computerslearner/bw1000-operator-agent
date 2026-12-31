"""Regression checks for host launch mode transport and actual worker evidence."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from runner.environment import child_environment
from runner.compiler import build_shapes
from runner import device_package
from optimization import isolation
from optimization.device_worker import verify_prepared_execution
from runner.observation import digest


class PreparedLaunchTests(unittest.TestCase):
    def test_device_mapping_stays_lazy_and_rechecks_each_access(self):
        with patch.object(isolation, "selected_devices", side_effect=[("first",), ("second",)]):
            self.assertEqual(isolation.DEVICES, ("first",))
            self.assertEqual(isolation.DEVICES, ("second",))

    def test_strict_package_cannot_use_generic_graph(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cid = "a" * 64
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"candidate_id": cid}))
            pkg = {"manifest": digest(manifest), "plan": {}, "cases": {"1": {"graph": {}, "io": []}}}
            (root / (cid + ".json")).write_text(json.dumps(pkg))
            with patch.object(device_package, "PACKAGES", root), \
                    patch.object(os, "environ", {"HLK_FORBID_CTYPE_FALLBACK": "1"}):
                with self.assertRaisesRegex(RuntimeError, "binding"):
                    device_package.load_graphs(root / "source", [1], {})
                os.environ["HLK_PREPARED_LAUNCH_BINDING"] = "{}"
                with patch.object(device_package, "prepared_launch_binding", return_value={}), \
                        patch.object(device_package, "LaunchGraph"), \
                        patch.object(device_package, "prepare_launch", side_effect=lambda graph: graph):
                    with self.assertRaisesRegex(RuntimeError, "fallback is forbidden"):
                        device_package.load_graphs(root / "source", [1], {})

    def test_binding_survives_worker_environment(self):
        with patch.object(os, "environ", {"HLK_PREPARED_LAUNCH_BINDING": "selected",
                                          "HLK_FORBID_CTYPE_FALLBACK": "1"}):
            self.assertEqual(child_environment()["HLK_PREPARED_LAUNCH_BINDING"], "selected")
            self.assertEqual(child_environment()["HLK_FORBID_CTYPE_FALLBACK"], "1")

    def test_local_compile_records_backend_only_when_available(self):
        def build(n):
            kernel = lambda: None
            if n < 3:
                kernel.__hcu_launch_backend__ = "prepared" if n == 1 else "ctypes"
            return kernel

        with TemporaryDirectory() as tmp, patch("runner.compiler.load_candidate") as load, \
                patch("runner.device_package.PACKAGES", Path(tmp) / "absent"):
            load.return_value.build.side_effect = build
            _, rows = build_shapes(None, [1, 2, 3], {}, tmp)
            self.assertEqual([r.get("launch_backend") for r in rows], ["prepared", "ctypes", None])

    def test_observed_backend_must_match_graph(self):
        with TemporaryDirectory() as tmp:
            pkg = Path(tmp)/"pkg.json"
            cases = {"1x128":{"graph":{"calls":[{}], "workspace":[]}},
                     "2x128":{"graph":{"calls":[{},{}], "workspace":[[[2,128],"float16"]]}}}
            pkg.write_text(json.dumps({"cases":cases}))
            rows = [{"shape":[1,128], "device_package_sha256":digest(pkg), "launch_backend":"prepared"},
                    {"shape":[2,128], "device_package_sha256":digest(pkg), "launch_backend":"ctypes"}]
            report = {"compile":{"shapes":rows}}
            verify_prepared_execution("evaluations", report, [pkg])
            rows[0]["launch_backend"] = "ctypes"
            with self.assertRaisesRegex(ValueError,"observed launch backend"):
                verify_prepared_execution("evaluations", report, [pkg])
