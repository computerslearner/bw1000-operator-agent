import unittest
from types import SimpleNamespace

from optimization.reduce_variants import dispatch, materialize
from optimization.shape_gates import assess_windows, classify, update
from runner.reduce_quality import validate_quality


class Gates(unittest.TestCase):
    def setUp(self):
        self.controls = [{"stable": True, "min_gain": .05124837}, {"stable": True, "min_gain": .036}]
        self.ok = [.01] * 3

    def test_previous_softmax_outcomes(self):
        self.assertEqual(classify([1.1325, 1.1357, 1.1323], self.ok, self.controls), "gain")
        self.assertEqual(classify([1.0448, 1.0461, 1.0459], self.ok, self.controls), "flat")

    def test_unstable_and_incomplete(self):
        self.assertEqual(classify([.9574, .9452, .9581], [.204, .116, .2], self.controls), "unstable")
        self.assertEqual(classify([1, 1, 1.2], self.ok, self.controls), "unstable")
        self.assertEqual(classify([1.3], self.ok, self.controls), "unconfirmed")
        self.assertEqual(classify([.85]*3, self.ok, self.controls), "loss")
        self.controls[0]["stable"] = False
        self.assertEqual(classify([2]*3, self.ok, self.controls), "unstable")

    def test_distinct_windows(self):
        shape = {"reference":{"relative_iqr":.02},"candidate":{"relative_iqr":.01}}
        runs = [{"label":label, "report":{"sha256":label},
                 "summary":{"shapes":{"M03":dict(shape, speedup=1 if i<2 else 1.13)}}}
                for i,label in enumerate(("control-1","control-2","screen","confirm-1","confirm-2"))]
        self.assertEqual(assess_windows(runs, ["M03"])["shapes"]["M03"]["status"], "gain")
        with self.assertRaises(ValueError):
            assess_windows(runs[:-1], ["M03"])
        runs[-1]["report"] = runs[-2]["report"]
        with self.assertRaises(ValueError):
            assess_windows(runs, ["M03"])

    def test_incumbent_needs_new_comparison(self):
        pool = {"g0":"a", "best":{"M03":"a","L03":"b"}}
        evidence = {"shapes":{"M03":{"status":"flat"},"L03":{"status":"gain"}}}
        self.assertEqual(update(pool, "c", evidence, {}), pool)
        advanced = update(pool, "c", evidence, {"b":evidence})
        self.assertEqual(advanced, {"g0":"a","best":{"M03":"a","L03":"c"}})
        self.assertEqual(pool["best"]["L03"], "b")

    def test_changed_launch_scope(self):
        from agent.reduce_search import validate_graph
        before = {"4096x1024": {}, "1024x256": {}}
        after = {**before,"4096x1024":{"graph":{"calls":[{"grid":[2048,1,1],"block":[256,1,1]}]}}}
        self.assertIn("L03",validate_graph(before,after,{"L03":(2,128)}))
        after["1024x256"] = {"changed":True}
        with self.assertRaises(ValueError):
            validate_graph(before,after,{"L03":(2,128)})

    def test_unknown_source_and_invalid_choices(self):
        parent = SimpleNamespace(manifest={"entry":"kernel.py"},files={"kernel.py":b"other"})
        with self.assertRaises(ValueError):
            materialize(None,parent,None,{"M03":(2,128)})
        for choices in ({}, {"L04":(2,128)}, {"M03":(1,128)}, {"M03":(4,256)}, {"M03":(2,True)}):
            with self.assertRaises(ValueError):
                dispatch(choices)
        self.assertNotIn("1024, 256", dispatch({"L03":(2,128)}))

    def test_reject_duplicate_failures_and_mismatch(self):
        shapes = [str(i) for i in range(10)]
        patterns = ["random_91001","random_91002","zeros","positive_constant","negative_constant",
                    "first_only","last_only","alternating_cancel"]
        cases = [{"shape":k,"pattern":p,"stream":stream,"passed":True,"cpu32_bad":0,
                  "second_cpu32_bad":0,"old_output_unchanged":True,"changed_input_reused":True}
                 for k in shapes for p in patterns for stream in ("default","nondefault","thread_nondefault")
                 if stream != "thread_nondefault" or p == patterns[0]]
        data = {"count":170,"checks":cases,"kernel_calls":340,"device":{"pci_bus_id":"pci"},
                "package_sha256":"sha","passed":True}
        self.assertTrue(validate_quality(data,"sha","pci",shapes))
        binding = {"backend":"hip-prepared-single-v1", "binary_sha256":"a"}
        prepared = dict(data, launch_binding=binding)
        self.assertTrue(validate_quality(prepared,"sha","pci",shapes,launch_binding=binding))
        with self.assertRaises(ValueError):
            validate_quality(data,"sha","pci",shapes,launch_binding=binding)
        with self.assertRaises(ValueError):
            validate_quality(prepared,"sha","pci",shapes)
        subset = dict(data, checks=cases[:102], count=102, kernel_calls=204)
        self.assertTrue(validate_quality(subset, "sha", "pci", shapes[:6], holdout=True))
        with self.assertRaises(ValueError):
            validate_quality(subset, "sha", "pci", shapes[:6])
        # Keep all six shapes and the same count, but substitute one stream.
        subset["checks"][-1] = subset["checks"][-2]
        with self.assertRaises(ValueError):
            validate_quality(subset, "sha", "pci", shapes[:6], holdout=True)
        for args in (("other","pci"),("sha","elsewhere")):
            with self.assertRaises(ValueError):
                validate_quality(data,*args,shapes)
        cases[-1]["cpu32_bad"]=1
        with self.assertRaises(ValueError):
            validate_quality(data,"sha","pci",shapes)
        data["passed"]=False
        self.assertFalse(validate_quality(data,"sha","pci",shapes))
        cases[-1]=cases[0]
        with self.assertRaises(ValueError):
            validate_quality(data,"sha","pci",shapes)
