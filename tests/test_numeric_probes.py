import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent import numeric_probes


class NumericProbeTests(unittest.TestCase):
    def test_source_campaign_rejects_bad_numerics_before_scoring_or_timing(self):
        from agent import source_scoring
        from runner.process import save
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            baseline=root/"baseline.json"
            package=root/"package.json"
            save(baseline,{"task_key":"matmul_bias_silu_v1","plan":{"block":256,"threads":128}})
            save(package,{})
            state={"spec":{"baseline":source_scoring.receipt(baseline),"limits":{"wall":60}},"started":time.time()}
            with patch.object(source_scoring.CandidateStore,"load",return_value=object()),patch.object(
                    source_scoring,"compile_package",return_value=package),patch.object(
                    numeric_probes,"verify",side_effect=ValueError("numeric rejection")) as verify,patch.object(
                    source_scoring,"score") as score:
                with self.assertRaisesRegex(ValueError,"numeric rejection"):
                    source_scoring.stage(state,root/"work","evaluation","runner.evaluate",[],["candidate"],0)
            verify.assert_called_once()
            score.assert_not_called()

    def test_both_registered_witnesses_are_required_and_failure_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            package=root/"package.json"
            package.write_text("{}")
            log=root/"process.log"
            candidate=SimpleNamespace(id="fixture",manifest={"task_hash":"task"})
            binding={"module":"fixture","prefix":"RESULT=","case_ids":["product","bias"]}
            def run(cases):
                log.write_text("RESULT="+json.dumps(cases)+"\n")
                with patch.object(numeric_probes,"container",return_value=([],lambda *a:None)),patch.object(
                        numeric_probes,"run_container",return_value=log):
                    return numeric_probes.verify(root/"probe",package,binding,candidate,0)
            with self.assertRaisesRegex(ValueError,"omitted"):
                run({"product":{"passed":True}})
            with self.assertRaisesRegex(ValueError,"witness failed"):
                run({"product":{"passed":True},"bias":{"passed":False}})
            evidence=json.loads((root/"semantic.json").read_bytes())
            self.assertFalse(evidence["passed"])
            self.assertEqual(evidence["task_hash"],"task")
            passed=run({"product":{"passed":True},"bias":{"passed":True}})
            self.assertTrue(passed["passed"])


if __name__=="__main__":
    unittest.main()
