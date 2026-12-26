import unittest

from agent.reduce_codegen import offline_command
from analysis.reduce_roundoff import reduce_order, tree


class CodegenTests(unittest.TestCase):
    def test_compiler_has_no_attached_devices(self):
        cmd = ["docker", "run", "--network=none", "--read-only", "--device", "/dev/kfd:/dev/kfd:rw",
               "--device", "/dev/dri/card1:/dev/dri/card1:rw", "--cap-drop=ALL"]
        offline_command(cmd)
        self.assertEqual(cmd, ["docker", "run", "--network=none", "--read-only", "--cap-drop=ALL"])
        with self.assertRaises(ValueError):
            offline_command(cmd+["--device=/dev/kfd"])
        with self.assertRaises(ValueError):
            offline_command(["docker", "run"])

    def test_every_leaf_contributes(self):
        import torch
        self.assertEqual(tree([1, 2, 3, 4, 5]), 15)
        for n in (2048, 6144, 8192, 12288):
            x = torch.ones((3, n), dtype=torch.float16)
            x[0, 0], x[1, -1] = -1., .5
            for order in ("serial", "pairs", "tree"):
                for compensate in (False, True):
                    self.assertTrue(torch.equal(reduce_order(x, order, compensate), x.float().sum(-1)))
        with self.assertRaises(ValueError):
            reduce_order(x[:, :-1], "pairs", True)
