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
                          {"path": "impl.py", "content": "def build(*args): raise ValueError()\n"}]}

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
