import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from agent.project import Handler, HANDLERS, start, run, ordered


class ProjectTests(unittest.TestCase):
    def config(self):
        return {"schema_version":1,"name":"test","stages":[
            {"id":"a","kind":"echo","needs":[],"inputs":{"value":3}},
            {"id":"b","kind":"echo","needs":["a"],"inputs":{"value":{"stage":"a","output":"value"}}}]}

    def test_dag_rejects_cycles_unknown_parameters_and_undeclared_artifact_dependencies(self):
        config=self.config()
        with patch.dict(HANDLERS,{"echo":Handler(lambda inputs,work:inputs,{"value"},set())}):
            self.assertEqual([x["id"] for x in ordered(config)],["a","b"])
            config["stages"][0]["needs"]=["b"]
            with self.assertRaises(ValueError):ordered(config)
            config=self.config();config["stages"][1]["needs"]=[]
            with self.assertRaises(ValueError):ordered(config)
            config=self.config();config["stages"][0]["inputs"]["bad"]=4
            with self.assertRaises(ValueError):ordered(config)

    def test_results_bind_downstream_and_completed_resume_does_not_dispatch(self):
        calls=[]
        def echo(inputs,work):
            calls.append(inputs["value"]);return inputs
        with tempfile.TemporaryDirectory() as tmp,patch.dict(HANDLERS,{"echo":Handler(echo,{"value"},set())}):
            start(Path(tmp),self.config());first=run(Path(tmp))
            self.assertEqual(first["status"],"completed")
            self.assertEqual(calls,[3,3])
            self.assertEqual(run(Path(tmp)),first)
            self.assertEqual(calls,[3,3])
            (Path(tmp)/"a/result.json").write_text("{}")
            with self.assertRaises(ValueError):run(Path(tmp))

    def test_unresolved_dispatch_is_not_repeated_and_prepared_code_drift_is_rejected(self):
        calls=[]
        def lost(inputs,work):
            calls.append(1);raise OSError("lost result")
        with tempfile.TemporaryDirectory() as tmp,patch.dict(HANDLERS,{"echo":Handler(lost,{"value"},set())}):
            start(Path(tmp),self.config())
            self.assertEqual(run(Path(tmp))["status"],"unknown")
            self.assertEqual(run(Path(tmp))["status"],"unknown")
            self.assertEqual(len(calls),1)


    def test_pause_finishes_current_stage_and_prepared_code_is_frozen(self):
        calls=[]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def echo(inputs,work):
                calls.append(inputs["value"])
                if len(calls)==1:(root/".pause-requested").touch()
                return inputs
            with patch.dict(HANDLERS,{"echo":Handler(echo,{"value"},set())}):
                start(root,self.config())
                self.assertEqual(run(root)["status"],"paused")
                self.assertEqual(calls,[3])
                (root/".pause-requested").unlink()
                self.assertEqual(run(root)["status"],"completed")
                self.assertEqual(calls,[3,3])
                with patch("agent.project.code_fingerprint",return_value={"changed":"hash"}):
                    with self.assertRaisesRegex(ValueError,"code changed"):run(root)

    def test_definite_failure_is_distinct_from_unknown_dispatch(self):
        from agent.project import StageFailed
        def failed(inputs,work):raise StageFailed("correctness rejected")
        with tempfile.TemporaryDirectory() as tmp,patch.dict(HANDLERS,{"echo":Handler(failed,{"value"},set())}):
            start(Path(tmp),self.config());state=run(Path(tmp))
            self.assertEqual(state["status"],"failed")
            self.assertEqual(state["stages"]["b"]["status"],"pending")
