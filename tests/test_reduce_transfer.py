import ast
import unittest

from agent.reduce_stream import configure
from agent.reduce_panel import check_graphs
from optimization.reduce_panel import geometry, summary
from optimization.reduce_variants import route_compile
from optimization.reduce_schedule import fixed


SOURCE = """import tilelang
import tilelang.language as T

def build(*axes, block=256, threads=128):
    kernel = make_func(*axes)
    compiled = tilelang.compile(kernel, target=get_target())
    return compiled
"""


class TransferTests(unittest.TestCase):
    def test_row_panel_must_hit_new_kernel(self):
        base = geometry()
        new = {k:dict(row,graph={"calls":[{"symbol":"stream_kernel",
                    "grid":[row["shape"][0],1,1],"block":[64,1,1]}]}) for k,row in base.items()}
        check_graphs(base,new)
        bad = next(iter(new.values()))
        bad["graph"]["calls"][0]["symbol"] = "original"
        with self.assertRaises(ValueError):
            check_graphs(base,new)
        with self.assertRaises(ValueError):
            summary({"timing":{}})
        def side(v):
            return {"wall_group_mean_us":{"median_us":v,"samples_us":[v]*15}}
        report = {"timing":{k:dict(reference=side(4),candidate=side(2)) for k in base}}
        self.assertEqual(summary(report)["shapes"]["511x8192"]["speedup"],2)

    def test_routes_argument_and_preserves_fallback(self):
        for source in (SOURCE, SOURCE.replace("compiled = ", "return ").replace("    return compiled",""),
                       SOURCE.replace("kernel", "内核").replace("axes","shape_axes")):
            changed = route_compile(source,{"M03":[2,128],"L03":[2,128]},
                                    {"L01":"pack2","L04":fixed("fold",4)})
            tree = ast.parse(changed)
            builds = [f for f in tree.body if getattr(f,"name",None)=="build"]
            self.assertEqual(len(builds),1)
            self.assertEqual(changed.count("tilelang.compile("),1)
            self.assertIn("target=get_target()",changed)
            self.assertIn("return original",changed)
            self.assertIn("return _stream_l04(M, N)",changed)

    def test_ambiguity_and_name_collisions(self):
        for source in (SOURCE.replace("tilelang.compile","compile2"), SOURCE+SOURCE,
                       SOURCE.replace("kernel", "_reduce_route"),
                       SOURCE.replace("compiled =", "a = tilelang.compile(kernel)\n    compiled ="),
                       SOURCE.replace("import tilelang.language as T","")):
            with self.assertRaises(ValueError):
                route_compile(source,{"M03":[2,128]},{})

    def test_requires_compatible_single_launch(self):
        graph = {"calls":[{"block":[128,1,1]}],"workspace":[]}
        case = {"io":[[[2048,8192],"float16"],[[2048,1],"float32"]],"graph":graph}
        pkg = {"plan":{"block":256,"threads":128},"cases":{"2048x8192":case}}
        start = {"source_sha256":"fresh","package":{},"launch_binding":{"backend":"prepared"}}
        plan = {"sources":[]}
        configure(plan,start,pkg)
        self.assertEqual(plan["order_check"]["g0_source"],"fresh")
        graph["calls"].append({})
        with self.assertRaises(ValueError):
            configure(plan,start,pkg)
