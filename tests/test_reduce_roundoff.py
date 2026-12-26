import unittest
import torch

from analysis.reduce_roundoff import diagnose, full_compensation


class RoundoffTests(unittest.TestCase):
    def test_odd_tail_and_cancellation(self):
        x = torch.tensor([[8192, .0001, -8192], [1, 2, 3]], dtype=torch.float16)
        self.assertTrue(torch.equal(full_compensation(x), x.double().sum(-1).float()))
        self.assertTrue(torch.equal(full_compensation(x[:, :1]), x[:, 0].float()))

    def test_full_tree_compared_independently(self):
        x = torch.ones((3, 2048), dtype=torch.float16)
        row = diagnose(x)
        self.assertEqual(len(row["outcomes"]), 6)
        self.assertEqual(row["attribution"]["full_vs_fp64"], 0)
        self.assertEqual(row["attribution"]["full_vs_cpu32"], 0)
