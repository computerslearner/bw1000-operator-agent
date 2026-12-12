import unittest

from runner.matmul_witnesses import CASES,make_inputs


class WitnessTests(unittest.TestCase):
    def test_exact_values_expose_half_accumulation_loss(self):
        import torch
        for case in CASES[:4]:
            a,b=make_inputs(case)
            expected=(a[0].float()*b[:,0].float()).sum().half()
            correct={'range':512.,'increments':31.75,'increments-reversed':31.75,'tail':.25}[case['pattern']]
            self.assertEqual(float(expected),correct)
            if case['pattern'] in ('range','increments'):
                wrong=torch.zeros((),dtype=torch.float16)
                for x,y in zip(a[0],b[:,0]):wrong=(wrong+x*y).half()
                self.assertNotEqual(float(wrong),correct)

    def test_offset_views_still_satisfy_contiguous_contract(self):
        a,b=make_inputs(CASES[-1])
        self.assertTrue(a.is_contiguous() and b.is_contiguous())
        self.assertEqual([a.storage_offset(),b.storage_offset()],[1,3])
        self.assertEqual([a.data_ptr()%16,b.data_ptr()%16],[2,6])


if __name__=='__main__':unittest.main()
