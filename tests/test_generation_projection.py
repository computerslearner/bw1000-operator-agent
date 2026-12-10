import copy
import unittest

from agent import generation_projection as proj


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.spec = proj.read(proj.SPEC)
        self.opt = {"mode":"observed_orders","sha256":proj.ref(proj.SPEC)["sha256"]}

    def test_public_context_and_frozen_binding(self):
        original = {"task":{"task_key":proj.TASK}}
        basic = proj.context(original,dict(self.opt,mode="basic"))
        detail = proj.context(original,self.opt)
        self.assertEqual(basic["public_projection"]["shapes"],detail["public_projection"]["shapes"])
        self.assertNotIn("order_observations",basic["public_projection"])
        self.assertEqual(len(detail["public_projection"]["order_observations"]),2)
        self.assertEqual(set(original),{"task"})
        with self.assertRaisesRegex(ValueError,"specification changed"):
            proj.protocol(dict(self.opt,sha256="wrong"),proj.TASK)

    def test_rows_bound_to_inputs_and_actual_check(self):
        rows = [{k:v for k,v in case.items() if k in ("shape","position","input_sha256","formal")}
                for case in self.spec["cases"]]
        for row in rows:row["check"]={"status":"provisional_pass"}
        self.assertTrue(proj.verdict(rows,self.spec))
        rows[0]["check"]={"status":"numeric_fail"}
        self.assertFalse(proj.verdict(rows,self.spec))
        self.assertNotIn("formal_stages",proj.feedback({"rows":rows},"basic")["points"][0])
        self.assertIn("formal_stages",proj.feedback({"rows":rows},"observed_orders")["points"][0])
        with self.assertRaises(ValueError):proj.verdict(rows[:-1],self.spec)
        bad=copy.deepcopy(rows)
        bad[1]["input_sha256"]=rows[0]["input_sha256"]
        with self.assertRaises(ValueError):proj.verdict(bad,self.spec)
