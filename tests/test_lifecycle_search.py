import unittest
from optimization.lifecycle_search import choose,replay


class LifecycleSearchTests(unittest.TestCase):
    def items(self):
        return [{"key":str(i),"plan":{"strategy":s},"vectors":{"none":[i],"logical":[i,i*i],"layered":[i,i*i,i%2]}}
                for i,s in enumerate(["a","b","c","a","b","c"])]

    def test_initial_design_is_matched_and_every_budget_is_an_actual_prefix(self):
        items=self.items()
        observations={r["key"]:{"key":r["key"],"wall_us":10-int(r["key"]),"status":"provisional_pass","process_seconds":1}
                      for r in items}
        for mode in ("none","logical","layered"):
            result=replay(items,observations,mode,10,17)
            self.assertEqual(len(result["history"]),6)
            self.assertEqual(result["actual_attempts"],6)
            self.assertEqual(len({r["key"] for r in result["history"]}),6)
        first=[choose(items,[],mode,17)["key"] for mode in ("none","logical","layered")]
        self.assertEqual(len(set(first)),1)

    def test_selector_has_no_access_to_unobserved_latencies(self):
        items=self.items()
        history=[{"key":str(i),"wall_us":i+1} for i in range(3)]
        one=choose(items,history,"layered",17)
        with self.assertRaises(ValueError):
            choose(items,[{"key":"outside","wall_us":1}],"layered",17)
        self.assertIn(one["key"],["3","4","5"])
        self.assertEqual(choose(items,history,"layered",17),one)

    def test_failed_candidates_consume_budget_and_cannot_be_best(self):
        items=self.items()
        observations={r["key"]:{"key":r["key"],"wall_us":None,"status":"failed","process_seconds":2}
                      for r in items}
        result=replay(items,observations,"none",3,17)
        self.assertEqual(result["failures"],3)
        self.assertIsNone(result["best"])
        self.assertEqual(result["replayed_process_seconds"],6)
