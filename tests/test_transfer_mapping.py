import unittest
from agent.holdout import project

EXAMPLE="""def _branch(m,n,k,bm,bn,bk,nt):
    with T.Kernel() as (_gx, _gy):
        _linear = _gy * 32 + _gx
        bx = _linear // 2 % 32
        by = _linear // 64 * 2 + _linear % 2
        use(bx,by)
def build(*dims):
    if dims == (512,4096,4096):
        return _branch(*dims,128,128,16,256)
"""


class TransferGrid(unittest.TestCase):
    def test_partial_group(self):
        text,_=project(EXAMPLE,{(512,4096,4096):(640,3584,4096)})
        self.assertNotIn("_linear",text)
        self.assertIn("by = _gy",text)

    def test_full_group(self):
        text,_=project(EXAMPLE,{(512,4096,4096):(768,3584,4096)})
        self.assertIn("_gy * 28",text)
        self.assertIn("_linear // 56",text)

    def test_unrecognized(self):
        with self.assertRaises(ValueError):
            project(EXAMPLE.replace("64 * 2","63 * 2"),{(512,4096,4096):(768,3584,4096)})
