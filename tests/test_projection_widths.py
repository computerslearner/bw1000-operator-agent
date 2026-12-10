import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from agent import generation_projection_widths as widths
from agent import generation_verified as verified
from agent.generation_evidence import ref
from runner.process import save

class WidthEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.spec=widths.inputs(ref(widths.SPEC),widths.worker.TASK)
        self.rows=[{k:c[k] for k in ("shape","position","input_sha256")} |
                   dict(formal=dict(P=1.,C=1.,D=1.,Y=1.),check=dict(status="provisional_pass"))
                   for c in self.spec["cases"]]

    def test_suite_hash_and_task_must_match(self):
        for option,task in [(ref(widths.SPEC),"matmul_v1"),(dict(ref(widths.SPEC),sha256="wrong"),widths.worker.TASK)]:
            with self.assertRaises(ValueError):widths.inputs(option,task)

    def test_device_log_and_all_inputs_control_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);log=path/"process.log";report=path/"widths.json"
            binding=dict(candidate="one",pci="0000:01:00.0")
            def write(rows,passed=True,device=None):
                raw=dict(rows=rows,pci=device or binding["pci"])
                log.write_text(widths.worker.PREFIX+json.dumps(raw)+"\n")
                save(report,dict(binding=binding,rows=rows,log=ref(log),passed=passed))
                return ref(report)
            receipt=write(self.rows)
            self.assertTrue(widths.replay(receipt,binding,self.spec))
            with self.assertRaises(ValueError):widths.replay(receipt,dict(binding,candidate="two"),self.spec)
            for rows in (self.rows[:-1],list(reversed(self.rows))):
                with self.assertRaises(ValueError):widths.replay(write(rows),binding,self.spec)
            with self.assertRaises(ValueError):widths.replay(write(self.rows,device="other"),binding,self.spec)
            self.rows[2]["check"]["status"]="numeric_fail"
            self.assertFalse(widths.replay(write(self.rows,False),binding,self.spec))
            with self.assertRaises(ValueError):widths.replay(write(self.rows),binding,self.spec)

    def test_verified_view_requires_supplementary_receipt_when_configured(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/"run";folder.mkdir()
            cfg=root/"config.json";save(cfg,dict(projection_width_validation=ref(widths.SPEC)))
            binding=dict(run_id="run",task=widths.worker.TASK,candidate="candidate",delivery="delivery")
            state=dict(id="run",task=widths.worker.TASK,candidate="candidate",delivery_receipt="delivery",config=ref(cfg))
            path=root/"engineering.json";save(path,dict(**binding,status="passed",passed=True))
            save(folder/"verified-shapes.json",dict(status="verified",binding=binding,report=ref(path)))
            with patch.object(widths,"checked_run",return_value=(None,False)) as check:
                with self.assertRaises(ValueError):verified.status_view(folder,state)
                self.assertIsNone(check.call_args.args[-1])
                self.assertTrue(check.call_args.kwargs["cached_only"])
    def test_only_opted_in_checks_reject_parallel_tile_initialization(self):
        from agent.generation_kernel_checks import kernel_findings
        source = ("import tilelang.language as TL\n@TL.prim_func\ndef main(A):\n"
                  "    TL.clear(A)\n    for lane in TL.Parallel(128):\n"
                  "        if lane < 67:\n            TL.clear(A)\n            A[lane] = 0\n")
        self.assertFalse(kernel_findings(source,"source.py"))
        rows=kernel_findings(source,"source.py",check_tile_fill=True)
        self.assertEqual([(r["kind"],r["line"]) for r in rows],[("tile_fill_inside_parallel",7)])

    def test_adaptive_edits_bind_original_bytes_and_leave_new_code_open(self):
        import hashlib
        from agent.generation_contract import LocalEditAdvisor
        source="def build(M,block=256,threads=128):\n    return M\n"
        config=dict(name="q",temperature=0.2,max_tokens=4096,enable_thinking=True)
        base=LocalEditAdvisor(config,source).request_data({"task":"matrix"})
        advisor=LocalEditAdvisor(dict(config,generation_repair="projection_adaptive_edits_v1"),source)
        changed=advisor.request_data({"task":"matrix"})
        schema=changed.pop("response_format")["json_schema"]["schema"]
        self.assertEqual(base,changed)
        self.assertEqual(schema["properties"]["parent_source_sha256"]["enum"],[hashlib.sha256(source.encode()).hexdigest()])
        self.assertEqual(schema["properties"]["edits"]["items"]["properties"]["new"],{"type":"string"})
