import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent import numeric_probes


class NumericProbeTests(unittest.TestCase):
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
