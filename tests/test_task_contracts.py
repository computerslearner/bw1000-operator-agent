import unittest
import torch

from tasks.add_relu_fp32_v1.reference import make_inputs, reference, validate_inputs


class TaskContractTests(unittest.TestCase):
    def test_reference_preserves_inputs_and_applies_relu(self):
        a = torch.tensor([-2., 1., 3.])
        b = torch.tensor([1., -4., 2.])
        before = (a.clone(), b.clone())
        torch.testing.assert_close(reference(a, b), torch.tensor([0., 0., 5.]))
        self.assertTrue(torch.equal(a, before[0]) and torch.equal(b, before[1]))

    def test_rejects_wrong_shape_dtype_layout_or_nonfinite(self):
        good = torch.ones(4)
        bad = [torch.ones(3), torch.ones(4, dtype=torch.float16),
               torch.ones(8)[::2], torch.full((4,), float("nan"))]
        for other in bad:
            with self.subTest(other=other):
                with self.assertRaises(ValueError):
                    validate_inputs(good, other)

    def test_input_generation_is_reproducible_and_tail_probe_is_positive(self):
        a, b = make_inputs(1003, 2, device="cpu", pattern="random")
        c, d = make_inputs(1003, 2, device="cpu", pattern="random")
        self.assertTrue(torch.equal(a, c) and torch.equal(b, d))
        a, b = make_inputs(1003, 0, device="cpu", pattern="tail_probe")
        self.assertEqual(reference(a, b)[-1].item(), 3.)


if __name__ == "__main__":
    unittest.main()
