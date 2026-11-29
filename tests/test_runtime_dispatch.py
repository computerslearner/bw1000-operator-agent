import json
import tempfile
import unittest
from pathlib import Path

import torch
from optimization.runtime_dispatch import BoundOperator, reference_catalog
from optimization.model_graph import ModelGraph


class RuntimeDispatchTests(unittest.TestCase):
    def test_cpu_and_uncompiled_shape_use_contract_reference_without_loading_device_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"catalog.json"
            reference_catalog("add_relu_fp16_v1",path)
            operator=BoundOperator(path)
            a=torch.tensor([-1.,2.,3.],dtype=torch.float16);b=torch.ones_like(a)
            result=operator(a,b,shape=(3,))
            self.assertTrue(torch.equal(result,torch.relu(a+b)))
            self.assertEqual(operator.stats["reference_calls"],1)
            self.assertEqual(operator.stats["device_calls"],0)
            with self.assertRaises(ValueError):operator(a.float(),b.float(),shape=(3,))

    def test_graph_checks_tensor_dependencies_and_composes_real_outputs(self):
        node={"id":"sum","operator":"add","inputs":["a","b"],"output":"c","shape":[{"tensor":"a","axis":0}]}
        spec={"schema_version":1,"inputs":["a","b"],"outputs":["c"],"nodes":[node]}
        calls=[]
        def call(a,b,*,shape,use_reference=False):
            calls.append((shape,use_reference));return a+b
        graph=ModelGraph(spec,{"add":call})
        result=graph({"a":torch.ones(3),"b":torch.ones(3)},reference_nodes={"sum"})
        self.assertTrue(torch.equal(result["c"],torch.full((3,),2.)))
        self.assertEqual(calls,[((3,),True)])
        bad={**spec,"nodes":[{**node,"inputs":["missing","b"]}]}
        with self.assertRaises(ValueError):ModelGraph(bad,{"add":call})
