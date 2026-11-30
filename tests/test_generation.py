import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import generation
from optimization.candidates import CandidateStore
from runner.task_registry import get_task_adapter


class GenerationTests(unittest.TestCase):
    task = "op01_f32_weekly_v2"

    def response(self):
        return {"entry": "main.py", "build_notes": "explicit output", "reason": "fixture",
                "files": [{"path": "main.py", "content": "from .impl import build\n"},
                          {"path": "impl.py", "content": "def build(*args, **kwargs): raise ValueError()\n"}]}

    def test_plain_module_transport_preserves_nested_source_and_rejects_incomplete_calls(self):
        from agent.generation import generation_advisor
        advisor = generation_advisor({"name":"test", "generation_output":"python_module",
                                      "temperature":0.7, "max_tokens":8192})
        code = 'def build(n):\n    return {"kind": "hcu", "shape": n}\n'
        def reply(content, reason="stop"):
            envelope = {"model":"test","usage":{"total_tokens":12},"choices":[
                {"message":{"content":content},"finish_reason":reason}]}
            raw = json.dumps(envelope).encode()
            return advisor.parse_response(raw,128)
        self.assertNotIn("response_format",advisor.request_data({}))
        parsed, usage = reply("```python\n" + code + "```")
        self.assertEqual(parsed["files"][0]["content"],code)
        self.assertEqual(usage["total_tokens"],12)
        with self.assertRaises(ValueError):
            reply("def build(n):\n    ...")
        with self.assertRaises(ValueError):
            reply(code,"length")

    def test_register_complete_multifile_root_without_import(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            with patch.object(generation, "CandidateStore", return_value=CandidateStore(work / "store")):
                response = self.response()
                response["entry"] += ":build"
                candidate = generation.register(self.task, response, work)
            self.assertEqual(set(candidate.files), {"main.py", "impl.py"})
            self.assertIsNone(candidate.manifest["parent_id"])

    def test_invalid_sources_rejected_before_registration(self):
        for name in ("../outside.py", "/outside.py", "main.py"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                response = self.response()
                response["files"][1]["path"] = name
                with self.assertRaises(ValueError):
                    generation.register(self.task, response, Path(directory))

    def test_prompt_example_is_independent_of_target(self):
        adapter = get_task_adapter(self.task)
        prompt = generation.context(adapter)
        self.assertNotEqual(prompt["example_path"], adapter.default_source)
        self.assertNotIn((generation.ROOT / adapter.default_source).read_text(), str(prompt))
        self.assertEqual(len(prompt["shapes"]), 8)

    def test_replay_failure_and_duplicate_id(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(generation, "RUNS", Path(directory)):
            rid = generation.report_run_id()
            with self.assertRaises(ValueError):
                generation.start(self.task, run_id=rid, replay={})
            before = (Path(directory) / rid / "generation.json").read_bytes()
            with self.assertRaises(FileExistsError):
                generation.start(self.task, run_id=rid, replay=self.response())
            state = generation.json.loads(before)
            self.assertEqual((state["stage"], state["status"], state["model_calls"]), ("register", "failed", 0))
            self.assertEqual((Path(directory) / rid / "generation.json").read_bytes(), before)

    def test_prepare_reduction_is_offline_and_detects_request_drift(self):
        # Both supported contracts must retain reasoning and request-drift protection.
        for mode,policy in (("python_module","complete_module_v3"),
                            ("source_lines_json","complete_module_v5_lines")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory, \
                    patch.object(generation, "RUNS", Path(directory)), \
                    patch.object(generation.Advisor, "propose", side_effect=AssertionError("unexpected model call")):
                config=generation.read(generation.CONFIG)
                config["model"].update(generation_output=mode,generation_policy=policy)
                config_path=Path(directory)/"config.json";generation.save(config_path,config)
                state = generation.prepare("op02_f32_weekly_v2",config_path=config_path)
                folder = Path(directory) / state["id"]
                self.assertEqual((state["status"], state["model_calls"]), ("awaiting_model", 0))
                request = generation.read(folder / "prepared_request.json")
                prompt = generation.json.loads(request["messages"][-1]["content"])
                self.assertEqual(prompt["input_order"], ["x"])
                self.assertEqual(len(prompt["shape_axes"]), 2)
                self.assertTrue(request["chat_template_kwargs"]["enable_thinking"])
                self.assertEqual(request["thinking_token_budget"],4096)
                if mode=="source_lines_json":
                    self.assertEqual(request["response_format"]["type"],"json_schema")
                else:
                    self.assertNotIn("response_format",request)
                generation.save(folder / "prepared_request.json", {})
                with self.assertRaisesRegex(ValueError, "prepared request"):
                    generation.resume(state["id"])
                self.assertFalse((folder / "request.json").exists())

    def test_resume_finished_generation_does_not_dispatch_again(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(generation, "RUNS", Path(directory)):
            state = generation.prepare(self.task)
            state.update(status="provisional_pass", model_calls=1)
            generation.save(Path(directory) / state["id"] / "generation.json", state)
            with patch.object(generation.Advisor, "propose", side_effect=AssertionError("duplicate call")):
                self.assertEqual(generation.resume(state["id"]), state)
