import unittest
import torch
from operator_bench import reduce_split_f32 as reduce


class SplitContractTests(unittest.TestCase):
    def test_geometry_includes_workspace_and_both_launches(self):
        g=reduce.geometry((128,4097),4)
        self.assertEqual(g['partial_blocks'],512)
        self.assertEqual(g['merge_blocks'],128)
        self.assertEqual(g['workspace_bytes'],2048)
        self.assertEqual(g['kernel_count'],2)
        self.assertEqual(reduce.geometry((1,4097),1)['workspace_bytes'],0)
        for splits in (0,3,True,8):
            with self.assertRaises(ValueError):reduce.geometry((1,4097),splits)

    def test_cases_cover_two_seeds_and_the_three_specials(self):
        cases=list(reduce.cases())
        self.assertEqual(len(cases),19)
        self.assertEqual(len({name for name,_,_ in cases}),19)
        self.assertTrue(all(x.dtype==torch.float32 and x.device.type=='cpu' for _,_,x in cases))
        self.assertIn('R06-tail', {name for name,_,_ in cases})

    def test_error_diagnostics_reject_wrong_axis_tail_dtype_and_input_mutation(self):
        x=torch.zeros(3,33);x[:,-1]=1
        bads=[lambda x:x.sum().reshape(1,1),lambda x:x[:,:-1].sum(-1,keepdim=True),
              lambda x:x.sum(-1,keepdim=True).half(),lambda x:x.zero_().sum(-1,keepdim=True)]
        for bad in bads:
            with self.assertRaises(AssertionError):reduce.check_case(bad,x,'cpu')


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip,'NVIDIA CUDA required')
class SplitCudaTests(unittest.TestCase):
    def test_all_candidates_all_cases_and_lifecycle(self):
        for splits in (1,2,4):
            r=reduce.check(splits)
            self.assertEqual(r['cases'],19)
            self.assertTrue(r['same_input_address_check'] and r['output_lifetime_check'])

    def test_current_stream_and_uneven_or_empty_segments(self):
        m=reduce.load_split()
        with torch.cuda.stream(torch.cuda.Stream()):
            for cols in (1,3,33,4097):
                x=torch.arange(2*cols,device='cuda',dtype=torch.float32).reshape(2,cols)/100
                for splits in (2,4):
                    torch.testing.assert_close(m.reduce_sum_split(x,256,splits),x.sum(-1,keepdim=True),atol=1e-3,rtol=1e-5)
        torch.cuda.synchronize()

    def test_invalid_inputs_are_rejected(self):
        fn=reduce.load_split().reduce_sum_split
        x=torch.ones(3,33,device='cuda')
        for bad,block,splits in [(x.half(),256,2),(x.cpu(),256,2),(x[:,::2],256,2),
                                 (x[:0],256,2),(x[:,:0],256,2),(x,128,2),(x,256,3)]:
            with self.assertRaises(RuntimeError):fn(bad,block,splits)


if __name__=='__main__':unittest.main()
