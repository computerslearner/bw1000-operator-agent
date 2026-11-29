import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from optimization.lifecycle_study import evaluate
from runner.observation import digest
from runner.process import save


class LifecycleStudyTests(unittest.TestCase):
    def test_published_measurement_restores_without_device_dispatch_and_rejects_plan_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            save(folder/"protocol.json",{})
            work=folder/"work";work.mkdir()
            item={"key":"plan","candidate":"source","manifest":"hash","plan":{"block":256,"threads":128}}
            record={"protocol_sha256":digest(folder/"protocol.json"),"key":item["key"],
                    "candidate":item["candidate"],"plan":item["plan"],"status":"failed","wall_us":None}
            save(work/"measurement.json",record)
            with patch("optimization.lifecycle_study.source_scoring.stage") as device:
                self.assertEqual(evaluate(folder,{},"task",item,work,{}),record)
                device.assert_not_called()
                item["plan"]={"block":256,"threads":64}
                with self.assertRaisesRegex(ValueError,"identity"):
                    evaluate(folder,{},"task",item,work,{})
