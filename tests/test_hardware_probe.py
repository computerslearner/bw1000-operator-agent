import json
import unittest
from optimization.hardware_probe import worker_result


class HardwareProbeTests(unittest.TestCase):
    def test_profiler_exit_zero_without_worker_receipt_is_not_success(self):
        self.assertIsNone(worker_result("HIP_PROF:exited with status:1\nHIP_PROF:finish","sha","case"))
        row={"candidate_package_sha256":"sha","case":"case","calls":20}
        text="PMC_WORKER_RESULT="+json.dumps(row)
        self.assertEqual(worker_result(text,"sha","case"),row)
        self.assertIsNone(worker_result(text,"other","case"))
        self.assertIsNone(worker_result(text+"\n"+text,"sha","case"))
