import unittest
from agent.generation_abi_validation import kernel_only_guard, verify_observations

class OriginalCallableGuardTests(unittest.TestCase):
 def test_sdk_view_and_allocation_work_but_reference_arithmetic_is_blocked(self):
  import torch
  x=torch.tensor([1.,2.,3.])
  with kernel_only_guard():
   y=torch.as_strided(x,(2,),(1,))
   z=torch.empty_like(x)
   with self.assertRaisesRegex(ValueError,'aten.add'):
    torch.add(x,x)
   with self.assertRaisesRegex(ValueError,'aten.sum'):
    torch.sum(x)
  self.assertEqual(y.data_ptr(),x.data_ptr())
  self.assertEqual(y.tolist(),[1.,2.])
  self.assertEqual(z.shape,x.shape)

if __name__=='__main__':unittest.main()


class CallableBindingTests(unittest.TestCase):
    def setUp(self):
        self.row = {"shape": [1, 128], "seed": 1237, "input_hash": "saved-input",
                    "check": {"status": "provisional_pass"}, "lifecycle": {"status": "provisional_pass"}}
        device = {"pci_bus_id": "0000:bf:00.0"}
        self.extra = {"device": device, "rows": [self.row.copy()]}
        self.package = {"cases": {"1x128": {"shape": [1, 128]}}}
        self.observed = {"device": device, "rows": [self.row], "passed": True, "compiles": [
            {"shape": [1, 128], "returned_callable": True, "out_idx": None}]}

    def test_matching_rows_and_failed_lifetime(self):
        self.assertTrue(verify_observations(self.observed, self.extra, self.package))
        self.row["lifecycle"] = {"status": "numeric_fail"}
        self.observed["passed"] = False
        self.assertFalse(verify_observations(self.observed, self.extra, self.package))

    def test_rejects_mismatched_input_or_duplicate_rows(self):
        self.row["input_hash"] = "another-input"
        with self.assertRaisesRegex(ValueError, "input coverage"):
            verify_observations(self.observed, self.extra, self.package)
        self.row["input_hash"] = "saved-input"
        self.observed["rows"].append(self.row)
        with self.assertRaisesRegex(ValueError, "input coverage"):
            verify_observations(self.observed, self.extra, self.package)

    def test_wrong_device_or_missing_compile_cannot_pass(self):
        self.observed["device"] = {"pci_bus_id": "0000:9e:00.0"}
        with self.assertRaisesRegex(ValueError, "device"):
            verify_observations(self.observed, self.extra, self.package)
        self.observed["device"] = self.extra["device"]
        self.observed["compiles"].clear()
        with self.assertRaisesRegex(ValueError, "compilation coverage"):
            verify_observations(self.observed, self.extra, self.package)

    def test_fused_matmul_requires_both_registered_roundings(self):
        from optimization.rounding_audit import TASK, WITNESSES
        self.observed["task"] = TASK
        with self.assertRaisesRegex(ValueError, "rounding coverage"):
            verify_observations(self.observed, self.extra, self.package)
        self.observed["rounding"] = {
            name: {"expected": values[-2], "omit_named_rounding": values[-1],
                   "observed": values[-2], "passed": True, "different_elements": 0}
            for name, values in WITNESSES.items()
        }
        self.assertTrue(verify_observations(self.observed, self.extra, self.package))
        witness = self.observed["rounding"]["bias"]
        value = witness.pop("observed")
        with self.assertRaisesRegex(ValueError, "observation"):
            verify_observations(self.observed, self.extra, self.package)
        witness["observed"] = witness["omit_named_rounding"]
        with self.assertRaisesRegex(ValueError, "observation"):
            verify_observations(self.observed, self.extra, self.package)
        witness["observed"] = value
        for count in (False, -1, 0.0):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "count"):
                witness["different_elements"] = count
                verify_observations(self.observed, self.extra, self.package)
        self.observed["rounding"]["bias"].update(passed=False, different_elements=1)
        self.observed["passed"] = False
        self.assertFalse(verify_observations(self.observed, self.extra, self.package))
