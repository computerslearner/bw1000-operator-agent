import json
import tempfile
import unittest
from pathlib import Path
from optimization.evidence_bundle import export, verify
from runner.observation import digest
from runner.process import save


class EvidenceBundleTests(unittest.TestCase):
    def test_export_closes_references_and_verifies_after_original_source_moves(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/"run";run.mkdir()
            evidence=root/"observation.json";save(evidence,{"status":"measured"})
            save(run/"result.json",{"evidence":{"path":str(evidence),"sha256":digest(evidence)}})
            target=root/"bundle"
            result=export(run,target,project_root=root,include_source=False)
            self.assertEqual(result["files"],2)
            again=export(run,target,project_root=root,include_source=False)
            self.assertEqual(again,result)
            evidence.unlink()
            self.assertEqual(verify(target)["status"],"passed")
            (target/"result.json").write_text("changed")
            with self.assertRaises(ValueError):verify(target)

    def test_missing_or_changed_evidence_and_modified_existing_exports_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/"run";run.mkdir();evidence=root/"observation.json"
            save(evidence,{"status":"measured"});ref={"path":str(evidence),"sha256":digest(evidence)}
            save(run/"result.json",ref);target=root/"bundle"
            export(run,target,project_root=root,include_source=False)
            (target/"result.json").write_text("user edit")
            with self.assertRaises(ValueError):export(run,target,project_root=root,include_source=False)
            save(evidence,{"status":"changed"})
            with self.assertRaises(ValueError):export(run,root/"other",project_root=root,include_source=False)
