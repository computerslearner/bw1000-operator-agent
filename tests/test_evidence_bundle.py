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


    def test_environment_symlink_is_recorded_as_external_dependency_without_copying_interpreter(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/"project";run=root/"run";run.mkdir(parents=True)
            outside=base/"python";outside.write_bytes(b"installed runtime")
            link=root/".venv/bin/python";link.parent.mkdir(parents=True);link.symlink_to(outside)
            save(run/"result.json",{"interpreter":str(link)})
            target=root/"bundle";result=export(run,target,project_root=root,include_source=False)
            manifest=json.loads((target/"manifest.json").read_bytes())
            self.assertEqual(result["files"],1)
            self.assertEqual(manifest["external_runtime_dependencies"][str(link)]["resolved_path"],str(outside))
            self.assertEqual(verify(target)["status"],"passed")
