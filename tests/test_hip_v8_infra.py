from __future__ import annotations

import os
import unittest
from unittest import mock


class TestHipV8InfraLauncher(unittest.TestCase):
    def test_prepare_launch_or_fallback_forbids_ctypes_when_env_set(self) -> None:
        from optimization.hip_compiler import prepare_launch_or_fallback

        sentinel = object()
        with mock.patch.dict(os.environ, {"HLK_FORBID_CTYPE_FALLBACK": "1"}), \
             mock.patch("runner.device_package.prepare_launch", side_effect=RuntimeError("no _hip_launch")):
            with self.assertRaises(RuntimeError):
                prepare_launch_or_fallback(sentinel)

    def test_prepare_launch_or_fallback_allows_ctypes_when_env_unset(self) -> None:
        from optimization.hip_compiler import prepare_launch_or_fallback

        sentinel = object()
        env = {k: v for k, v in os.environ.items() if k != "HLK_FORBID_CTYPE_FALLBACK"}
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch("runner.device_package.prepare_launch", side_effect=RuntimeError("no _hip_launch")):
            fn, backend = prepare_launch_or_fallback(sentinel)
            self.assertIs(fn, sentinel)
            self.assertEqual(backend, "ctypes")

    def test_prepare_launch_or_fallback_reports_prepared_on_success(self) -> None:
        from optimization.hip_compiler import prepare_launch_or_fallback

        sentinel = object()
        prepared = object()
        with mock.patch("runner.device_package.prepare_launch", return_value=prepared):
            fn, backend = prepare_launch_or_fallback(sentinel)
            self.assertIs(fn, prepared)
            self.assertEqual(backend, "prepared")
