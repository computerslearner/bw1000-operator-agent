import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.advisor import Advisor
from agent.source_preflight import validate_sources


class ModelBackendTests(unittest.TestCase):
    config={"name":"test","base_url":"http://unused/v1","max_tokens":8192,"temperature":0.7,"timeout_seconds":1}

    def response(self):
        return json.dumps({"model":"test","choices":[{"finish_reason":"stop","message":{"content":'{"ok":true}'}}],
                           "usage":{"total_tokens":12}}).encode()

    def test_receipt_replays_response_and_never_reissues_unknown_dispatch(self):
        with tempfile.TemporaryDirectory() as folder, patch(
                "agent.model_backends.ChatCompletionsBackend.dispatch",return_value=self.response()) as send:
            advisor=Advisor(self.config)
            advisor.propose({},folder,1)
            advisor.propose({},folder,1)
            self.assertEqual(send.call_count,1)
            receipt=json.loads((Path(folder)/"request-state.json").read_bytes())
            self.assertEqual(receipt["status"],"parsed")
            (Path(folder)/"response.json").unlink()
            with self.assertRaises(ConnectionError):
                advisor.propose({},folder,1)
            self.assertEqual(send.call_count,1)

    def test_deadline_is_bounded_and_late_response_is_not_published(self):
        done=threading.Event()
        def slow(*args):
            done.wait(1)
            return self.response()
        with tempfile.TemporaryDirectory() as folder, patch(
                "agent.model_backends.ChatCompletionsBackend.dispatch",side_effect=slow):
            start=time.monotonic()
            with self.assertRaises(TimeoutError):
                Advisor(self.config).propose({},folder,0.05)
            self.assertLess(time.monotonic()-start,0.7)
            done.set()
            state=json.loads((Path(folder)/"request-state.json").read_bytes())
            self.assertEqual(state["status"],"model_result_unknown")
            self.assertFalse((Path(folder)/"response.json").exists())

    def test_bad_response_is_retained_and_not_reissued(self):
        with tempfile.TemporaryDirectory() as folder, patch(
                "agent.model_backends.ChatCompletionsBackend.dispatch",return_value=b"bad-json") as send:
            for _ in range(2):
                with self.assertRaises(ValueError):
                    Advisor(self.config).propose({},folder,1)
            self.assertEqual(send.call_count,1)
            self.assertEqual((Path(folder)/"response.json").read_bytes(),b"bad-json")

    def test_preflight_binds_the_actual_call_without_evaluating_defaults(self):
        valid = ("M,N,K,block,threads", "M,N,K,/,*,block,threads",
                 "*axes,block,threads", "M,N,K,**launch",
                 "M,N,K,block=unavailable_default(),threads=128")
        invalid = ("M,N,block,threads=128", "M,N,K,*,block,threads,extra",
                   "M,N,K,/,block,*,threads,required", "M,N,*,block,threads")
        for signature in (*valid, *invalid):
            with self.subTest(signature=signature):
                body = f"def build({signature}):\n    return 1\n".encode()
                if signature in valid:
                    self.assertEqual(validate_sources({"main.py":body}, "main.py", 3)["status"], "passed")
                else:
                    with self.assertRaisesRegex(ValueError, "shape arguments plus block and threads"):
                        validate_sources({"main.py":body}, "main.py", 3)

    def test_preflight_resolves_relative_build_without_execution(self):
        files={"main.py":b"from .impl import build\n",
               "impl.py":b"raise RuntimeError('must not execute')\ndef build(n, *, block=256, threads=128):\n    return 1\n"}
        self.assertEqual(validate_sources(files,"main.py",1)["status"],"passed")
        for code in [b"def build(n):\n    return 1\n",b"def build(*shape,**kw):\n    ...\n",
                     b"def build(n,*,block=1,threads=1):\n    pass\n",b"def build("]:
            with self.assertRaises((ValueError,SyntaxError)):
                validate_sources({"main.py":code},"main.py",1)
