import sys
import tempfile
import time
import unittest
from pathlib import Path

from runner.process import run_command


class ProcessTests(unittest.TestCase):
    def test_timeout_terminates_only_the_owned_process_group(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            marker = root / "escaped"
            child = f"import time; from pathlib import Path; time.sleep(1.5); Path({str(marker)!r}).touch()"
            script = root / "hang.py"
            script.write_text("import subprocess,sys,time\n"
                              f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
                              "time.sleep(20)\n")
            result = run_command([sys.executable, str(script)], root / "log",
                                 timeout_seconds=.25, output_limit_bytes=1024)
            self.assertEqual(result["status"], "timed_out")
            time.sleep(1.6)
            self.assertFalse(marker.exists())

    def test_output_is_bounded_and_nonzero_exit_is_not_success(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "log"
            result = run_command([sys.executable, "-c", "print('x'*100000)"], path,
                                 timeout_seconds=5, output_limit_bytes=1024)
            self.assertEqual(result["status"], "output_limit")
            self.assertLessEqual(path.stat().st_size, 1024)
            result = run_command([sys.executable, "-c", "raise SystemExit(7)"], path,
                                 timeout_seconds=5, output_limit_bytes=1024)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["returncode"], 7)
