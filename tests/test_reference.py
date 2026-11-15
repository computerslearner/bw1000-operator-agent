import unittest
import torch
from solutions.reference import relu, reduce_sum, add_relu


class ReferenceTests(unittest.TestCase):
    def test_relu_values_and_no_mutation(self):
        x = torch.tensor([-10000., -1., 0., 2., 10000.])
        before = x.clone()
        self.assertTrue(torch.equal(relu(x), torch.tensor([0., 0., 0., 2., 10000.])))
        self.assertTrue(torch.equal(x, before))

    def test_reduction_axis_and_shape(self):
        x = torch.tensor([[1., -1., 3.], [-4., 5., 0.]])
        torch.testing.assert_close(reduce_sum(x), torch.tensor([[3.], [1.]]))

    def test_empty_last_dimension(self):
        self.assertEqual(reduce_sum(torch.empty(3, 0)).shape, (3, 1))
        self.assertTrue(torch.equal(reduce_sum(torch.empty(3, 0)), torch.zeros(3, 1)))

    def test_fusion_preserves_order_and_shape(self):
        torch.testing.assert_close(add_relu(torch.tensor([-2., 3.]), torch.tensor([1., -1.])),
                                   torch.tensor([0., 2.]))


if __name__ == '__main__':
    unittest.main()
