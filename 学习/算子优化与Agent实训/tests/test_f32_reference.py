import unittest

import torch

from operator_bench.advanced_f32_reference import (
    ref_layer_norm,
    ref_matmul_bias_silu,
    ref_residual_rms_norm,
)


class F32ReferenceTests(unittest.TestCase):
    def test_layer_norm_includes_beta_and_uses_last_dimension(self):
        x = torch.tensor([[-3.0, -3.0, -3.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0]])
        gamma = torch.tensor([0.5, 1.0, 1.5])
        beta = torch.tensor([-0.25, 0.0, 0.25])
        y = ref_layer_norm(x, gamma, beta)
        torch.testing.assert_close(y, beta.expand_as(y), atol=1e-5, rtol=1e-5)

    def test_matmul_bias_silu_keeps_both_rounding_points(self):
        a = torch.tensor([[1.0]], dtype=torch.float16)
        b = torch.tensor([[1.0, 2048.0]], dtype=torch.float16)
        bias = torch.tensor([2 ** -11, 1.0], dtype=torch.float16)
        y = ref_matmul_bias_silu(a, b, bias)
        c = torch.tensor([[1.0, 2048.0]], dtype=torch.float16)
        d = (c.float() + bias.float()).to(torch.float16)
        expected = (d.float() * torch.sigmoid(d.float())).to(torch.float16)
        torch.testing.assert_close(y, expected, atol=0, rtol=0)

    def test_residual_rms_norm_rounds_residual_before_statistics(self):
        x = torch.tensor([[2048.0, 1.0, 0.0]], dtype=torch.float16)
        residual = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float16)
        gamma = torch.ones(3, dtype=torch.float16)
        y = ref_residual_rms_norm(x, residual, gamma)
        rounded = (x.float() + residual.float()).to(torch.float16).float()
        expected = (rounded * torch.rsqrt((rounded * rounded).mean(-1, keepdim=True) + 1e-5)).half()
        torch.testing.assert_close(y, expected, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
