import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent import generation_flow as flow
from optimization.jobs import publish_report, ReportPublicationError
from runner.process import save


class ReportPublication(unittest.TestCase):
    def test_publish_recovers_after_storage_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/"score"/"run"
            source.mkdir(parents=True)
            (source/"report.json").write_text("ready")
            parent=root/"reports"
            parent.write_text("blocked")
            target=parent/"evaluations"/"run"
            with self.assertRaises(ReportPublicationError):
                publish_report(source,target)
            self.assertTrue((source/"report.json").exists())
            parent.unlink()
            publish_report(source,target)
            self.assertEqual((target/"report.json").read_text(),"ready")

    def test_resume_consumes_staged_report_without_reevaluation(self):
        rid="20261202_105646_851279_eea5c9"
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            work=root/"attempt"
            stage=work/"evaluation-1"
            pending=stage/"score"/"published"/rid
            pending.mkdir(parents=True)
            c=SimpleNamespace(id="c",manifest_sha256="m",manifest={"task_hash":"t"})
            state={"status":"report_pending","task":"task","plan":{"block":128}}
            report={"run_id":rid,"status":"provisional_pass","source_candidate_id":"c",
                    "source_manifest_sha256":"m","task_hash":"t","plan":state["plan"],
                    "execution_backend":"isolated-device","device_packages":{"c":"package"}}
            save(pending/"report.json",report)
            save(work/"evaluation.stage.json",{"arguments":["task","c",state["plan"]],
                 "attempts":[{"directory":str(stage),"run_id":rid,"status":"interrupted_or_failed"}]})
            with patch.object(flow,"ROOT",root),patch("agent.generation.evaluate") as run:
                path,actual=flow.evaluate_once(work,state,None,c)
            self.assertEqual(actual,report)
            self.assertEqual(path,root/"reports/evaluations"/rid/"report.json")
            run.assert_not_called()
