import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from optimization.candidates import CandidateStore
from optimization.registry import extension
from runner.task_registry import get_task_adapter
from runner.weekly import check_call, check_lifecycle

KEY = "silu_fp16_dev_v1"


class SiLUExtensionTests(unittest.TestCase):
    def test_fresh_process_discovers_task_and_components(self):
        code = (
            "import json; from runner.task_registry import get_task_adapter; "
            "from optimization.registry import get_task_extension; "
            "a=get_task_adapter('"+KEY+"'); e=get_task_extension(a.key); "
            "print(json.dumps([a.contract_descriptor()['adapter_version'], "
            "len(e.resolve('candidate_space')(a.key)),e.resolve('backend').name]))"
        )
        result = subprocess.run([sys.executable,"-c",code],check=True,capture_output=True,text=True)
        self.assertEqual(json.loads(result.stdout),[1,4,"hcu"])

    def test_reference_checks_tail_mutation_and_output_lifetime(self):
        task=get_task_adapter(KEY).task
        inputs=task.reference.make_inputs({"N":1003,"pattern":"tail_probe","seed":None})
        def missing_tail(x):
            output=task.reference.reference(x)
            output[-1]=0
            return output
        result=check_call(task,missing_tail,inputs,atol=task.atol,rtol=task.rtol)
        self.assertEqual(result["status"],"numeric_fail")
        result=check_lifecycle(task,task.reference.reference,inputs,atol=task.atol,rtol=task.rtol)
        self.assertEqual(result["status"],"provisional_pass")
        with self.assertRaises(ValueError):
            task.reference.validate_inputs(torch.tensor([17],dtype=torch.float16))

    def test_search_uses_registered_space_analyzer_backend_and_ir(self):
        from optimization import fusion_search
        from tasks.silu_fp16_dev_v1.extensions import space, features
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            store=CandidateStore(root/"sources")
            calls=[]
            def backend(work,task_key,candidate,plan,*,name,slot_fd):
                calls.append((task_key,plan,slot_fd))
                report=root/"evaluation.json"
                data={"status":"provisional_pass","timing":{"shapes":[
                    {"shape_id":f"E0{i}","candidate":{"wall_group_mean_us":{"median_us":10+i}}}
                    for i in range(1,5)]}}
                report.write_text(json.dumps(data))
                return report,data
            handlers={"candidate_space":space,"analyzer":features,"backend":backend}
            with patch.object(fusion_search,"CandidateStore",return_value=store), patch.object(
                    fusion_search,"resolve_task_component",side_effect=lambda k,c:handlers[c]), patch.object(
                    fusion_search,"device_slot",return_value=nullcontext(9)):
                path=fusion_search.search(KEY,"grid",1,seed=17,directory=root/"search")
                first=json.loads(path.read_bytes())
                fusion_search.search(KEY,"grid",1,seed=17,directory=root/"search")
            self.assertEqual(len(calls),1)
            attempt=first["attempts"][0]
            self.assertEqual(attempt["ir"]["task_key"],KEY)
            self.assertEqual(attempt["ir"]["numeric_profile"],"SiLU-FP16-dev-v1")
            self.assertEqual(attempt["ir"]["source"]["candidate_id"],attempt["candidate_id"])
            self.assertGreater(attempt["wall_geomean_us"],0)

    def test_profile_cli_uses_the_registered_parser(self):
        from runner import profile
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"metadata.json").write_text(json.dumps({"task_key":KEY}))
            with patch.object(sys,"argv",["profile","--analyze",str(root)]), patch(
                    "optimization.registry.resolve_task_component") as resolve:
                parser=resolve.return_value
                parser.return_value={"status":"analyzed"}
                self.assertEqual(profile.main(),0)
                resolve.assert_called_once_with(KEY,"profile_parser")
                parser.assert_called_once_with(str(root))
