"""Regression checks for host launch mode transport and actual worker evidence."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from runner.environment import child_environment
from optimization.device_worker import verify_prepared_execution
from runner.observation import digest


class PreparedLaunchTests(unittest.TestCase):
    def test_binding_survives_worker_environment(self):
        with patch.dict(os.environ, {"HLK_PREPARED_LAUNCH_BINDING": "selected"}):
            self.assertEqual(child_environment()["HLK_PREPARED_LAUNCH_BINDING"], "selected")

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
