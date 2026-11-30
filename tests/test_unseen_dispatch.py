import unittest
from optimization.unseen_dispatch import choose, ranking

class UnseenSelection(unittest.TestCase):
 def setUp(self):
  self.table={'candidates':['half_output','late256','fp32_eager'],'rows':[
   {'shape':[1,18944,3584],'valid':{'half_output':True,'late256':True,'fp32_eager':True},'us':{'half_output':133.,'late256':732.,'fp32_eager':756.}},
   {'shape':[128,18944,3584],'valid':{'half_output':False,'late256':True,'fp32_eager':True},'us':{'late256':891.,'fp32_eager':1018.}}]}
 def test_global_correctness_domain(self):
  for p in ['nearest','weighted3']:
   self.assertEqual(choose(self.table,[1,4864,896],p),'late256')
   self.assertEqual(choose(self.table,[128,8960,1536],p),'late256')
 def test_local_neighbor_is_explicit_extrapolation(self):
  self.assertEqual(choose(self.table,[7,4864,896],'nearest_domain'),'half_output')
  self.assertEqual(choose(self.table,[128,4864,896],'nearest_domain'),'late256')
 def test_engineering_and_original_domains(self):
  self.assertEqual(choose(self.table,[1,4864,896],'engineering'),'half_output')
  self.assertEqual(choose(self.table,[7,4864,896],'engineering'),'late256')
  self.assertEqual(choose(self.table,[1,4864,896],'original'),'late256')
  self.assertEqual(choose(self.table,[1,18944,3584],'original'),'half_output')
 def test_target_labels_are_not_a_selector_input(self):
  first=choose(self.table,[7,8960,1536],'nearest_domain')
  self.table['target_measurements']={'poison':'must not read'}
  self.assertEqual(first,choose(self.table,[7,8960,1536],'nearest_domain'))
 def test_width_term_cancels_neighbor_order(self):
  a=ranking(self.table,[7,4864,896]);b=ranking(self.table,[7,8960,1536])
  self.assertEqual([x['shape'] for x in a],[x['shape'] for x in b])
 def test_only_deployable_exception_can_trigger_fallback(self):
  from types import SimpleNamespace
  from optimization.unseen_dispatch import FrozenDispatch
  a=SimpleNamespace(shape=(1,896));b=SimpleNamespace(shape=(896,4864))
  def throws(*args):raise RuntimeError('observable execution error')
  runtime=FrozenDispatch(self.table,'fixed_half',{'half_output':throws,'late256':lambda *args:'safe'},[1,4864,896])
  self.assertEqual(runtime(a,b,None),'safe');self.assertEqual(len(runtime.fallbacks),1)
  runtime=FrozenDispatch(self.table,'fixed_half',{'half_output':lambda *args:'numerically_wrong','late256':lambda *args:'safe'},[1,4864,896])
  self.assertEqual(runtime(a,b,None),'numerically_wrong');self.assertEqual(runtime.fallbacks,[])
  with self.assertRaises(ValueError):runtime(SimpleNamespace(shape=(7,896)),b,None)
if __name__=='__main__':unittest.main()
