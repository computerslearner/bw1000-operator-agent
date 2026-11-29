import unittest
from analysis.pmc_fields import parse_text


class PMCFieldTests(unittest.TestCase):
    def text(self):
        return '\n'.join('kernel-name:"kernel"\n kernel dispatch index   '+str(i)+
              '\n grid size   128\n work group size   128\n vgpr count   28\n sgpr count   16\n shared memory size   1024\n scratch size   0\n L1 cache unit is active   0.1(%)\n' for i in range(2))

    def test_resource_counts_require_exact_kernel_and_complete_dispatches(self):
        data=parse_text(self.text(),"kernel",2)
        self.assertEqual(data["reported_resources"]["vgpr count"],28)
        self.assertEqual(data["reported_resources"]["sgpr count"],16)
        self.assertIn("occupancy",data["unknown"])
        self.assertNotIn("occupancy",data["reported_resources"])
        with self.assertRaises(ValueError):parse_text(self.text(),"other",2)
        with self.assertRaises(ValueError):parse_text(self.text(),"kernel",3)
        with self.assertRaises(ValueError):parse_text(self.text().replace("vgpr count   28","vgpr count   unknown"),"kernel",2)
