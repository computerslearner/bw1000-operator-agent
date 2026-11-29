import ast
import tempfile
import unittest
from pathlib import Path

from analysis.lifecycle_models import get_model
from analysis.lifecycle_evidence import analyze
from optimization.candidates import CandidateStore
from optimization.source_transforms import apply
from runner.contract import ROOT
from runner.task_registry import get_task_adapter


class LifecycleModelTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.store=CandidateStore(self.root/"store")

    def parent(self,task):
        source=ROOT/get_task_adapter(task).default_source
        return self.store.register(task,source.parent,source.name)

    def test_specialized_source_is_bound_to_model_and_numerical_edit_is_unknown(self):
        task="residual_rmsnorm_v1"
        parent=self.parent(task)
        plan={"strategy":"recompute","tile":None,"threads":128,"block":256}
        child,_=apply(self.store,task,parent,plan,"storage_strategy")
        value=get_model(task).analyze(child,[7,1003],plan)
        self.assertIsNotNone(value)
        self.assertEqual(value["summary"]["peaks"]["logical_stage:block:fragment"],4100)
        self.assertEqual(value["source_manifest_sha256"],child.manifest_sha256)
        changed=child.files[child.manifest["entry"]].decode().replace("T.float32(1e-05)","T.float32(0.01)")
        self.assertNotEqual(changed,child.files[child.manifest["entry"]].decode())
        path=self.root/"altered";path.mkdir()
        (path/child.manifest["entry"]).write_text(changed)
        foreign=self.store.register(task,path,child.manifest["entry"])
        self.assertIsNone(get_model(task).analyze(foreign,[7,1003],plan))

    def test_live_peaks_distinguish_writeback_and_partial_fusion(self):
        for task,strategy,shape,expected in [
            ("residual_rmsnorm_v1","writeback",[7,1003],14042),
            ("matmul_bias_silu_v1","partial",[16,16,16],512)]:
            parent=self.parent(task)
            plan={"strategy":strategy,"tile":None if task.startswith("residual") else [16,16,16],
                  "threads":128,"block":256}
            child,_=apply(self.store,task,parent,plan,"storage_strategy")
            value=get_model(task).analyze(child,shape,plan)
            self.assertEqual(value["summary"]["peaks"]["logical_stage:invocation:workspace"],expected)

    def test_another_plan_or_candidate_cannot_supply_compiled_evidence(self):
        parent=self.parent("residual_rmsnorm_v1")
        plan={"strategy":"retain","tile":None,"threads":128,"block":256}
        report={"source_candidate_id":parent.id,"source_manifest_sha256":parent.manifest_sha256,
                "task_hash":parent.manifest["task_hash"],"plan":{"block":256,"threads":64}}
        with self.assertRaisesRegex(ValueError,"another execution plan"):
            analyze(parent,[7,1003],plan,report=report)
        report["source_candidate_id"]="other"
        with self.assertRaisesRegex(ValueError,"another source"):
            analyze(parent,[7,1003],plan,report=report)

    def test_pmc_resources_cannot_cross_shape_specializations(self):
        import json
        from unittest.mock import patch
        from runner.process import save
        from agent.source_scoring import receipt
        parent=self.parent("matmul_bias_silu_v1")
        plan={"strategy":"full","tile":[16,16,16],"block":256,"threads":128}
        package=self.root/"package.json";save(package,{})
        graph={"calls":[{"symbol":"kernel","grid":[1,1,1],"block":[128,1,1],"shared":1024,"args":[0]}],"workspace":[]}
        case={"io":[[[16,16],"float16"]],"graph":graph}
        bundle={"cases":{"16x16x16":case}}
        report={"source_candidate_id":parent.id,"source_manifest_sha256":parent.manifest_sha256,
                "task_hash":parent.manifest["task_hash"],"plan":{"block":256,"threads":128},"device":{"pci_bus_id":"pci"}}
        resource=self.root/"resource.json"
        facts={"candidate":parent.id,"source_manifest_sha256":parent.manifest_sha256,"case":"16x16x16",
               "package_sha256":receipt(package)["sha256"],"device_pci_bus_id":"pci","reported_resources":{"vgpr count":28}}
        save(resource,facts)
        with patch("analysis.lifecycle_evidence.bound_package",return_value=(parent,package,bundle)):
            value=analyze(parent,[16,16,16],plan,report=report,pmc=receipt(resource))
            self.assertEqual(value["hardware_resources"]["reported_resources"]["vgpr count"],28)
            save(resource,{**facts,"case":"32x32x32"})
            with self.assertRaisesRegex(ValueError,"another shape"):
                analyze(parent,[16,16,16],plan,report=report,pmc=receipt(resource))
