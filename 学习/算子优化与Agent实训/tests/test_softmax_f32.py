import unittest
import torch

from operator_bench.advanced_f32_check import _softmax_cases, _check_softmax_case, check_f32
from operator_bench.advanced_f32_cuda import load_advanced_f32_cuda


class SoftmaxEvaluatorTests(unittest.TestCase):
    def test_special_cases_detect_unstable_and_cross_row_implementations(self):
        cases = {name: x for name, _, x in _softmax_cases()}
        shifted = cases["R02-row_shift-2026"]
        with self.assertRaisesRegex(AssertionError, "non-finite"):
            _check_softmax_case(lambda x: x.exp() / x.exp().sum(-1, keepdim=True), shifted, "cpu")
        with self.assertRaises(AssertionError):
            _check_softmax_case(lambda x: torch.softmax(x.flatten(), 0).reshape_as(x), shifted, "cpu")
        spike = cases["R03-spike"]
        self.assertEqual(spike.argmax(-1).tolist(), [3, 10])
        report = _check_softmax_case(lambda x: torch.softmax(x, -1), spike, "cpu")
        self.assertEqual(report["over_threshold_count"], 0)

    def test_rejects_input_mutation_wrong_dtype_and_noncontiguous_output(self):
        x = torch.randn(3, 33)
        def modifies_input(value):
            value.add_(1)
            return torch.softmax(value, -1)
        for candidate in (modifies_input, lambda t: torch.softmax(t, -1).half(),
                          lambda t: torch.softmax(t, -1).t().contiguous().t()):
            with self.subTest(candidate=candidate), self.assertRaises(AssertionError):
                _check_softmax_case(candidate, x, "cpu")
        self.assertEqual(_check_softmax_case(lambda t: torch.softmax(t, -1), x, "cpu")["status"],
                         "provisional_pass")


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "NVIDIA CUDA required")
class SoftmaxCudaTests(unittest.TestCase):
    def test_full_v2_matrix_and_specials(self):
        report = check_f32(task="softmax_f32", device="cuda")
        self.assertEqual(report["cases"], 19)
        self.assertTrue(report["output_lifetime_check"])

    def test_current_stream_block_extremes_and_invalid_inputs(self):
        module = load_advanced_f32_cuda()
        with torch.cuda.stream(torch.cuda.Stream()):
            x = torch.rand(3, 4097, device="cuda")
            for block in (32, 1024):
                y = module.softmax_f32(x, block)
                torch.testing.assert_close(y, torch.softmax(x, -1), atol=1e-5, rtol=1e-5)
        for bad_x, block in ((x.half(), 256), (x[:, ::2], 256),
                             (x.flatten(), 256), (x[:0], 256), (x, 96)):
            with self.subTest(shape=bad_x.shape, block=block), self.assertRaises(RuntimeError):
                module.softmax_f32(bad_x, block)


if __name__ == "__main__":
    unittest.main()
