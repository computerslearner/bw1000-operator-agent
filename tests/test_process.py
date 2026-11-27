import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from optimization.jobs import device_slot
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


    def test_subprocess_keeps_device_slot_after_controller_closes_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ready, release = root / 'ready', root / 'release'
            command = (f"from pathlib import Path\nimport time\n"
                       f"Path({str(ready)!r}).touch()\n"
                       f"while not Path({str(release)!r}).exists(): time.sleep(.01)\n")
            outcome = []
            thread = None
            try:
                with device_slot(root / "lock") as fd:
                    def run():
                        outcome.append(run_command([sys.executable, "-c", command], root / "log",
                                                   timeout_seconds=5, output_limit_bytes=1024, pass_fds=(fd,)))
                    thread = threading.Thread(target=run)
                    thread.start()
                    until = time.monotonic() + 3
                    while not ready.exists() and time.monotonic() < until:
                        time.sleep(.01)
                    self.assertTrue(ready.exists(), "worker did not start")
                with self.assertRaisesRegex(RuntimeError, "busy"):
                    with device_slot(root / "lock"):
                        self.fail("a second job entered while the worker still owned the lock")
            finally:
                release.touch()
                if thread is not None:
                    thread.join(timeout=6)
            self.assertEqual(outcome[0]["status"], "passed")
            with device_slot(root / "lock"):
                pass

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

    def test_timeout_propagates_through_an_evaluator_that_owns_another_worker_session(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);marker=root/'escaped_nested_worker'
            child=f"import time;from pathlib import Path;time.sleep(1.2);Path({str(marker)!r}).touch()"
            parent=root/'nested.py'
            parent.write_text('import sys\nfrom runner.process import run_command\n'+
                f"run_command([sys.executable,'-c',{child!r}],{str(root/'inner.log')!r},timeout_seconds=10,output_limit_bytes=1024)\n")
            result=run_command([sys.executable,str(parent)],root/'outer.log',timeout_seconds=.4,
                               output_limit_bytes=1024,env=__import__('runner.environment',fromlist=['child_environment']).child_environment())
            time.sleep(1.3)
            self.assertFalse(marker.exists(),'nested worker survived its evaluation budget')
            self.assertEqual(result['status'],'timed_out')
