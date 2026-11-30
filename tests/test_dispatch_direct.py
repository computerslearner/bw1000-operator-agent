import unittest
from optimization.dispatch_direct_study import balanced_result,decide_scope
class DirectPair(unittest.TestCase):
 def test_opposed_orders_are_combined_symmetrically(self):
  def t(a,b):return {'reference':{'median_us':a},'candidate':{'median_us':b},'speedup':a/b,'stable':True}
  r=balanced_result(t(120,60),t(66,132))
  self.assertAlmostEqual(r['speedup'],2.)
  self.assertAlmostEqual(r['original_us']/r['nearest_domain_us'],2.)
 def row(self,speed=1.2,correct=True):
  return {'correct':correct,'qualified':True,'minimum_gain':.03,
   'direct':{'speedup':speed,'stable':True},'oracle':{'speedup':.98,'stable':True}}
 def test_failure_has_no_complete_scope_gain(self):
  d=decide_scope([self.row(),self.row(correct=False),self.row()])
  self.assertFalse(d['supported']);self.assertEqual(d['coverage'],2/3);self.assertIsNone(d['geomean_speedup'])
 def test_worst_regression_cannot_be_hidden_by_geomean(self):
  d=decide_scope([self.row(2),self.row(2),self.row(.8)])
  self.assertFalse(d['supported']);self.assertGreater(d['worst_regression'],.1)
 def test_independent_family_scope_is_mandatory(self):
  self.assertTrue(decide_scope([self.row() for _ in range(3)])['supported'])
  with self.assertRaises(ValueError):decide_scope([self.row() for _ in range(9)])
if __name__=='__main__':unittest.main()
