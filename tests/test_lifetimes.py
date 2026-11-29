import ast
import unittest

from analysis.lifetimes import Lifetime, summarize, compiled_lifetimes, feature_vector
from analysis.source_lifetimes import extract


class LifetimeTests(unittest.TestCase):
    def life(self,name,size,first,last,storage="fragment",unit="block"):
        return Lifetime(name,(size,),"float32",storage,unit,first,last,"logical_stage","static_model")

    def test_peaks_keep_units_and_timeline_separate_and_use_last_use(self):
        values=[self.life("a",4,0,1),self.life("b",8,1,2),
                self.life("global",100,0,2,"workspace","invocation")]
        peaks=summarize(values)["peaks"]
        self.assertEqual(peaks["logical_stage:block:fragment"],48)
        self.assertEqual(peaks["logical_stage:invocation:workspace"],400)
        with self.assertRaises(ValueError):
            self.life("reversed",4,2,1)

    def test_unknown_bytes_stay_unknown_instead_of_becoming_zero(self):
        item=Lifetime("dynamic",None,"float32","fragment","block",None,None,"source_line","source_lexical")
        value=summarize([item])
        self.assertIsNone(value["peaks"]["source_line:block:fragment"])
        self.assertIsNone(item.to_dict()["bytes"])
        with self.assertRaises(ValueError):
            feature_vector([1,2,3],[item],"layered")

    def test_compiled_use_peak_is_distinct_from_allocation_reservation(self):
        def call(args):
            return {"args":args,"symbol":"kernel","grid":[1,1,1],"block":[64,1,1],"shared":512}
        case={"io":[[],[]],"graph":{"workspace":[[[4],"float32"],[[8],"float32"]],
              "calls":[call([0,2]),call([2,1]),call([0,3]),call([3,1])]}}
        value=compiled_lifetimes(case)
        self.assertEqual(value["reserved_workspace_bytes"],48)
        self.assertEqual(value["summary"]["peaks"]["launch:invocation:workspace"],32)
        self.assertIsNone(value["physical_dram_bytes"])
        self.assertEqual(value["launches"][0]["dynamic_shared_bytes_per_block"],512)

    def test_source_extraction_never_executes_code_and_marks_dynamic_shape_unknown(self):
        code=b"""raise RuntimeError("must never import")
def build(m,n,*,block=256,threads=128):
    width=max(threads,1 << (n-1).bit_length())
    def main():
        with T.Kernel(m, threads=threads) as row:
            a=T.alloc_fragment((width,), "float16")
            b=T.alloc_shared((evil(),), "float32")
            a[0]=1
            out[0]=a[0]
"""
        result=extract({"k.py":code},{"m":7,"n":1003,"block":256,"threads":128})
        rows={r["name"]:r for r in result["lifetimes"]}
        self.assertEqual(rows["k.py:main:a"]["bytes"],2048)
        self.assertIsNone(rows["k.py:main:b"]["bytes"])
        self.assertEqual(rows["k.py:main:a"]["extent"],"source_line")
        self.assertIsNone(rows["k.py:main:a"]["recomputable"])
        self.assertIn("private_register_liveness",result["unknown"])

    def test_feature_modes_do_not_change_common_inputs(self):
        lives=[self.life("x",8,0,1),self.life("shared",16,0,1,"shared")]
        none=feature_vector([1,2,3],lives,"none")
        logical=feature_vector([1,2,3],lives,"logical")
        layered=feature_vector([1,2,3],lives,"layered")
        self.assertEqual(none,[1,2,3])
        self.assertEqual(logical[:3],none)
        self.assertEqual(layered[:3],none)
        self.assertNotEqual(len(logical),len(layered))

    def test_branch_dependent_extent_is_not_treated_as_a_known_constant(self):
        code=b"def build(m,n,*,block=256,threads=128):\n    def main():\n        with T.Kernel(m,threads=threads) as row:\n            if input_dependent:\n                width=32\n            else:\n                width=64\n            x=T.alloc_fragment((width,), \"float32\")\n            out[0]=x[0]\n"
        row=extract({"k.py":code},{"m":1,"n":64,"block":256,"threads":128})["lifetimes"][0]
        self.assertIsNone(row["bytes"])
