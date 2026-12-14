import ast
import unittest

from agent.reduce_adaptive import program_menu, rejected_shapes
from agent.reduce_search import validate_graph
from optimization.reduce_program import PROGRAMS, emit
from optimization.reduce_variants import WIDE, specialize_inline


class ProgramTests(unittest.TestCase):
    def test_launch_coverage_and_scope(self):
        for name, (order,width,threads) in PROGRAMS.items():
            text = emit(name)
            ast.parse(text)
            self.assertIn(f"threads={threads}", text)
            if name != "prefetch":
                self.assertEqual(text.count("T.shfl_xor"),6)
                self.assertEqual("T.sync_threads" in text, threads > 64)
                for key in ("L02","L04"):
                    n = WIDE[key][1]
                    stride = threads*width
                    ix = [base+j+t*width+part*stride for base in range(0,n,2*stride)
                          for t in range(threads) for j in range(width) for part in range(2)]
                    self.assertEqual(sorted(ix),list(range(n)))
            case = {"graph":{"calls":[{"block":[threads,1,1],"grid":[2048,1,1]}]}}
            validate_graph({"2048x4096":{}},{"2048x4096":case},{},{"L02":name})
        with self.assertRaises(KeyError):
            emit("ordered_v8_t128()")
        src = ("def build(*shape_axes, block=256, threads=128):\n"
               "    M, N = shape_axes\n    T.clear(a)\n"
               "    if threads > block: pass\n"
               "    return tilelang.compile(reduce_sum_fp16, target=_target())\n")
        for target in ("L01","M02"):
            with self.assertRaises(ValueError):
                specialize_inline(src,{"M03":[2,128]},{target:"prefetch"})

    def test_failure_attribution(self):
        mapping = {"L02":"ordered_v2_t128","L04":"ordered_v8_t128"}
        bad = {"shape_id":"L04","M":2048,"N":8192,"status":"numeric_fail"}
        check = {"status":"numeric_fail","correctness":{"cases":[bad]+[{"status":"provisional_pass"}]*25}}
        data = {"checks":[{"shape":"2048x4096","passed":True} for _ in range(170)]}
        self.assertEqual(rejected_shapes(check,data,mapping),{"L04"})
        data["checks"][0]["passed"] = False
        self.assertEqual(rejected_shapes(check,data,mapping),set(mapping))
        for field,value in (("status","runtime_error"),("shape_id","L02"),("N",4096)):
            with self.assertRaises(ValueError):
                check["correctness"]["cases"][0] = dict(bad,**{field:value})
                rejected_shapes(check,data,mapping)

    def test_menu_conditions(self):
        diagnostics = {"L04":{"focus":"try_vector_load"},"L02":{"focus":"try_load_overlap"}}
        first = program_menu([],{},diagnostics)
        self.assertEqual(len(first),9)
        self.assertIn("L02=ordered_v2_t128|L04=ordered_v8_t128", first)
        history = [{"mapping":next(iter(first.values())), "feedback":{
            "L02":{"status":"flat"},"L04":{"status":"quality_failed"}}}]
        options = program_menu(history,{"L02":"ordered_v2_t128"},diagnostics)
        self.assertIn("L04=prefetch",options)
        self.assertTrue(all("L02" not in row and "ordered" not in row["L04"] for row in options.values()))
        self.assertEqual(program_menu(history,history[0]["mapping"],diagnostics),{})
