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


    def test_runtime_catalog_consumes_agent_candidate_and_rejects_foreign_task(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from agent.source_scoring import receipt
        from optimization.runtime_dispatch import freeze
        from runner.process import save
        from runner.task_registry import get_task_adapter
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);task="add_relu_fp16_v1";task_hash=get_task_adapter(task).contract_descriptor()["task_hash"]
            report={"status":"provisional_pass","task_hash":task_hash,"source_candidate_id":"a"*64,
                    "candidate_id":"baseline","plan":{"block":256,"threads":128},"device":{"pci_bus_id":"pci"},
                    "timing":{"shapes":[{"shape_id":"D","N":3,"candidate":{"wall_group_mean_us":{"median_us":5.}}}]}}
            base=root/"base.json";agent=root/"agent.json";save(base,report)
            save(agent,{**report,"source_candidate_id":"c"*64,"candidate_id":"new-source"})
            package=root/"package.json";save(package,{})
            search=root/"search.json";save(search,{"task":task,"status":"completed","attempts":[{
                "status":"provisional_pass","wall_geomean_us":5.,"candidate_id":"a"*64,"plan":report["plan"],"evaluation":receipt(base)}]})
            def package_for(observed):return SimpleNamespace(id=observed["source_candidate_id"]),package,{}
            with patch("analysis.device_resources.bound_package",side_effect=package_for),patch(
                    "runner.observation.observation_task",return_value=(SimpleNamespace(key=task),[])):
                result=freeze(search,root/"catalog.json",extra_evaluations=[receipt(agent)])
                self.assertEqual({r["candidate"] for r in result["entries"]},{"a"*64,"c"*64})
                self.assertEqual(result["agent_evaluations"],[receipt(agent)])
            with patch("runner.observation.observation_task",return_value=(SimpleNamespace(key="other"),[])):
                with self.assertRaisesRegex(ValueError,"this task"):freeze(search,root/"bad.json",extra_evaluations=[receipt(agent)])
