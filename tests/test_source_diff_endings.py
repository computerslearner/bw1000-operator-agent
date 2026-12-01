import difflib
from pathlib import Path
import tempfile
import unittest

from optimization.candidates import apply_diff, encode_unified_diff


class SourceDiffEndingsTests(unittest.TestCase):
    def test_round_trip_model_source(self):
        cases=[("x=1","x=2"),("x=1","x=1\n"),("x=1\n","x=1"),
               ("a=1\nlast=3","a=2\nlast=3"),("arg=2\r\n)","arg=3\r\n)\r\n")]
        for before, after in cases:
            with self.subTest(before=before, after=after), tempfile.TemporaryDirectory() as parent:
                root=Path(parent)/"source"
                root.mkdir()
                path=root/"generated.py"
                path.write_bytes(before.encode())
                lines=difflib.unified_diff(before.splitlines(True),after.splitlines(True),
                                           fromfile="a/generated.py",tofile="b/generated.py")
                apply_diff(root,encode_unified_diff(lines))
                self.assertEqual(path.read_bytes(),after.encode())
