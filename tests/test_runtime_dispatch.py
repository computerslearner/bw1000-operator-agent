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


    def test_probe_rejects_oversized_inputs_and_invalid_substitution_masks_before_dispatch(self):
        from optimization.runtime_probe import validate_request
        node={"id":"sum","operator":"add","inputs":["a","b"],"output":"c","shape":[{"tensor":"a","axis":0}]}
        request={"graph":{"schema_version":1,"inputs":["a","b"],"outputs":["c"],"nodes":[node]},
                 "catalogs":{"add":{}},"inputs":{k:{"shape":[3],"dtype":"float16"} for k in ("a","b")},
                 "paths":{"original":["sum"],"candidate":[]},"reference_path":"original","seed":17,"atol":0.001,"rtol":0.002}
        validate_request(request)
        request["inputs"]["a"]["shape"]=[2048]*4
        with self.assertRaisesRegex(ValueError,"storage"):validate_request(request)
        request["inputs"]["a"]["shape"]=[3];request["paths"]["candidate"]=["missing"]
        with self.assertRaisesRegex(ValueError,"substitution"):validate_request(request)

    def test_changed_specialization_cannot_bypass_package_binding(self):
        from runner.process import save
        from runner.task_registry import get_task_adapter
        from agent.source_scoring import receipt
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);catalog=root/"catalog.json"
            value=reference_catalog("add_relu_fp16_v1",catalog);plan={"block":256,"threads":128}
            package=root/"package.json";save(package,{"manifest":"b"*64,"plan":plan,"cases":{"3":{}}})
            report=root/"report.json";save(report,{"status":"provisional_pass","task_hash":value["task_hash"],
                "source_candidate_id":"a"*64,"source_manifest_sha256":"b"*64,"plan":plan,"device_packages":{"a"*64:"c"*64}})
            value["entries"]=[{"key":"source","candidate":"a"*64,"evaluation":receipt(report),"package":receipt(package)}]
            save(catalog,value)
            with self.assertRaisesRegex(ValueError,"specialization"):BoundOperator(catalog)
