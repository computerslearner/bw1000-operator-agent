import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from runner.task_registry import read_catalog, adapter_from_record
from optimization.registry import extension
from optimization.plans import CandidatePlan


class ExtensionContractTests(unittest.TestCase):
    def test_catalog_rejects_future_versions_and_duplicate_tasks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"tasks").mkdir()
            path = root/"tasks/task_catalog.json"
            for catalog in ({"schema_version":"2.0","tasks":[]},
                            {"schema_version":"1.0","tasks":[{"task_id":"x"},{"task_id":"x"}]}):
                path.write_text(json.dumps(catalog))
                with patch("runner.task_registry.ROOT",root), self.assertRaises(ValueError):
                    read_catalog()

    def test_adapter_rejects_unknown_missing_fields_and_escaping_source(self):
        record = read_catalog()["rmsnorm_v1"]
        bad_bindings = [dict(record["adapter"], version=2),
                        dict(record["adapter"], version=True),
                        dict(record["adapter"], unexpected=1),
                        dict(record["adapter"], source="kernels/../../outside.py"),
                        dict(record["adapter"], module="subprocess:run")]
        missing = dict(record["adapter"])
        missing.pop("module")
        bad_bindings.append(missing)
        for binding in bad_bindings:
            with self.subTest(binding=binding), self.assertRaises(ValueError):
                adapter_from_record({**record,"adapter":binding})

    def test_extension_freezes_bindings_and_checks_schema(self):
        fields = {"candidate_space":"optimization.candidate_spaces:empty",
                  "analyzer":None,"profile_parser":None,"selector":None,"backend":"hcu"}
        value = extension("new_task",1,fields)
        fields["backend"]="other"
        self.assertEqual(value.resolve("backend").name,"hcu")
        with self.assertRaises(TypeError):
            value.components["backend"]="other"
        for version, bindings in ((2,fields),(True,fields),(1,{}),
                                  (1,{**fields,"extra":None}),
                                  (1,{**fields,"analyzer":"bad-entry"}),
                                  (1,{**fields,"backend":42})):
            with self.subTest(version=version, bindings=bindings), self.assertRaises((ValueError,TypeError)):
                extension("new_task",version,bindings)

    def test_plan_round_trip_and_invalid_numeric_values(self):
        plan = {"strategy":"retain","threads":128,"block":256,"tile":None}
        self.assertEqual(CandidatePlan.from_dict(plan).to_dict(),plan)
        for bad in ({**plan,"threads":True},{**plan,"threads":0},{**plan,"tile":[16,16]},
                    {**plan,"block":65537},{**plan,"tile":[16,16,0]},{**plan,"unexpected":0}):
            with self.subTest(plan=bad), self.assertRaises(ValueError):
                CandidatePlan.from_dict(bad)
