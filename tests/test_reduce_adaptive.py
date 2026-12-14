import ast
import unittest

from agent.reduce_adaptive import compact, kernel_time, menu
from agent.reduce_search import validate_graph
from optimization.reduce_variants import ADAPTIVE, adaptive_kernel


class AdaptiveSearchTests(unittest.TestCase):
    def test_independent_choices_and_early_stop(self):
        first = menu([], {})
        self.assertEqual(len(first), 9)
        h = [{"mapping":{"L02":"pack4","L04":"unroll"}}]
        second = menu(h, {})
        self.assertEqual(len(second), 4)
        self.assertTrue(all(m["L02"] != "pack4" and m["L04"] != "unroll"
                            for m in second.values()))
        self.assertTrue(all(set(m) == {"L04"} for m in menu(h, {"L02":"pack4"}).values()))
        self.assertFalse(menu(h, h[0]["mapping"]))
        h.append({"mapping": second["1"]})
        last = menu(h, {})
        self.assertEqual(len(last), 1)
        self.assertFalse(menu(h + [{"mapping":last["1"]}], {}))

    def test_prompt_discards_raw_counters(self):
        facts = {"L02":{"shape":[2048,4096],"wall_us":16,"kernel_us":15,"counter":999}}
        history = [{"mapping":{"L02":"pack4"},"compiled":{"sgpr":99},
                    "feedback":{"L02":{"status":"flat","speedup":1.01,"kernel_us":15}}}]
        prompt = compact(facts, history, {"1":{"L02":"wave64"}})
        self.assertEqual(set(prompt["targets"]["L02"]), {"shape","wall_us","kernel_us"})
        self.assertEqual(set(prompt["history"][0]["L02"]), {"tried","status","speedup","kernel_us"})
        self.assertNotIn("compiled", str(prompt))

    def test_profile_cannot_cross_candidates_or_shapes(self):
        data = {"source_candidate_id":"a","shape_id":"L02","shape":[2048,4096],
                "observations":[{"name":"kernel_median_us","value":15}]}
        self.assertEqual(kernel_time(data,"L02","a"), 15)
        for key, cid in (("L02","b"),("L04","a")):
            with self.assertRaises(ValueError):
                kernel_time(data,key,cid)

    def test_mapping_and_emitted_kernel(self):
        for name, threads in ADAPTIVE.items():
            text = adaptive_kernel(name)
            ast.parse(text)
            self.assertIn(f"threads={threads}", text)
            self.assertEqual("coalesced_width" in text, name == "pack4")
            self.assertEqual("T.unroll" in text, name == "unroll")
            case = {"graph":{"calls":[{"block":[threads,1,1],"grid":[2048,1,1]}]}}
            validate_graph({"2048x8192":{}},{"2048x8192":case},{},{"L04":name})
