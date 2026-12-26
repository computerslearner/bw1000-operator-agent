import unittest
from copy import deepcopy

from optimization.matrix_stages import layout,verify_graph
from agent.holdout import PANEL,project


class TestTwoLaunch(unittest.TestCase):
    def test_topology(self):
        for mode,shape,cfg in [("split",(512,512,512),(64,64,64,256)),
                ("epilogue",(4096,512,4096),(128,128,16,256))]:
            spec=layout(mode,shape,cfg)
            graph=dict(binaries=["product","finish"],workspace=spec["workspace"],
                       calls=[dict(binary=i,grid=spec["grid"][i],block=spec["block"][i],
                                   args=spec["args"][i],shared=0) for i in (0,1)])
            verify_graph(mode,shape,cfg,graph)
            for field,value in [("args",[1,2]),("binary",0),("grid",[1,1,1])]:
                wrong=deepcopy(graph)
                wrong["calls"][1][field]=value
                with self.assertRaises(ValueError):
                    verify_graph(mode,shape,cfg,wrong)
            for override in ({"calls":graph["calls"][:1]},{"workspace":[]},
                             {"workspace":[[[1],"float32"]]}):
                with self.assertRaises(ValueError):
                    verify_graph(mode,shape,cfg,graph|override)

    def test_incomplete_k(self):
        for k in (513,576):
            with self.assertRaises(ValueError):
                layout("split",(512,512,k),(64,64,64,256))

    def test_projection_scope(self):
        body = """def build(*dims):
    cfg = {(16, 256): (16, 256)}.get(dims)
    if dims == (16, 256):
        return wrap(*dims, 16, 256)
"""
        result,count=project(body,{(16,256):(24,256)})
        self.assertEqual(count,2)
        self.assertIn("(24, 256): (16, 256)",result)
        self.assertIn("if dims == (24, 256)",result)
        self.assertIn("wrap(*dims, 16, 256)",result)
        for cases in PANEL.values():
            self.assertEqual([k[0] for k in cases],list("SMMLL"))
