import unittest
from runner.workload_protocol import resource_preflight, noise_gate

class WorkloadProtocolTests(unittest.TestCase):
    def test_real_projection_is_resource_bounded_not_dimension_capped(self):
        result=resource_preflight('matmul_v1',[128,18944,3584],free_bytes=8*2**30)
        self.assertEqual(result['weight_bytes'],135790592)
        self.assertTrue(result['admitted'])
        self.assertEqual(result['flops'],2*128*3584*18944)
    def test_invalid_geometry_and_insufficient_memory(self):
        for shape in ([0,2,3],[True,2,3],[1,-2,3]):
            with self.assertRaises(ValueError):resource_preflight('matmul_v1',shape,free_bytes=8*2**30)
        self.assertFalse(resource_preflight('matmul_v1',[128,18944,3584],free_bytes=100)['admitted'])
    def test_two_self_controls_required_and_no_nonfinite_approval(self):
        def pair(a,b):return {'reference':{'samples_us':a},'candidate':{'samples_us':b}}
        stable=pair([10]*9,[10.1]*9)
        self.assertFalse(noise_gate([stable])['passed'])
        self.assertTrue(noise_gate([stable,stable])['passed'])
        self.assertAlmostEqual(noise_gate([stable,stable])['minimum_gain'],.03)
        self.assertFalse(noise_gate([stable,pair([10]*9,[13]*9)])['passed'])
        self.assertFalse(noise_gate([stable,pair([float('nan')]*9,[10]*9)])['passed'])
