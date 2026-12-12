import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.reconcile_handoff02 import (
    historical_audit, model_edits, source_text, verify_manifest, verify_revision,
)


class HandoffArchiveTests(unittest.TestCase):
    def test_only_reconstruction_fields_explain_old_digest(self):
        previous = {"rows": [{"tokens": 7}], "cost": {"tokens": 7}}
        current = copy.deepcopy(previous)
        current["rows"][0].update(source_reconstruction=[1], preflight_rejected_sources=[])
        wanted = hashlib.sha256((json.dumps(previous, ensure_ascii=False, indent=2)+"\n").encode()).hexdigest()
        self.assertEqual(json.loads(historical_audit(current, wanted)), previous)
        current["cost"]["tokens"] = 8
        with self.assertRaises(ValueError):
            historical_audit(current, wanted)

    def test_full_source_preserves_whitespace_and_removes_only_whole_fence(self):
        self.assertEqual(source_text("\n\ndef build():\n pass\n"), "\n\ndef build():\n pass\n")
        self.assertEqual(source_text("\n```python\ndef build():\n pass\n```\n"), "def build():\n pass\n")
        with self.assertRaises(ValueError):
            source_text("explanation\n```python\ndef build():\n pass\n```")

    def test_model_edit_matches_complete_unique_lines_and_restores_delimiter(self):
        original = "def build():\n    return 1\n"
        result = model_edits({"generated.py": original.encode()}, [
            {"path":"generated.py", "before":"    return 1", "after":"    return 2"}])
        self.assertEqual(result["generated.py"], b"def build():\n    return 2\n")
        with self.assertRaises(ValueError):
            model_edits({"generated.py":b"x\nx\n"}, [{"path":"generated.py","before":"x","after":"y"}])
        with self.assertRaises(ValueError):
            model_edits({"generated.py":original.encode()}, [{"path":"../other.py","before":"x","after":"y"}])

    def test_candidate_manifest_identity_is_not_just_a_claimed_file_hash(self):
        source = b"def build():\n pass\n"
        value = dict(schema_version=1,task_key="task",task_hash="a"*64,entry="generated.py",
                     files={"generated.py":hashlib.sha256(source).hexdigest()},parent_id=None,patch_sha256=None)
        encoded = (json.dumps(value,sort_keys=True,ensure_ascii=True,indent=2)+"\n").encode()
        value["candidate_id"] = hashlib.sha256(encoded).hexdigest()
        raw = (json.dumps(value,sort_keys=True,ensure_ascii=True,indent=2)+"\n").encode()
        self.assertEqual(verify_manifest(raw,{"generated.py":source})["candidate_id"], value["candidate_id"])
        with self.assertRaises(ValueError):
            verify_manifest(raw,{"generated.py":source+b"\n"})

    def test_verification_detects_tampering_without_rewriting_receipts(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder/"data.json").write_bytes(b"{}\n")
            manifest = {"files":{"data.json":hashlib.sha256(b"{}\n").hexdigest()}}
            (folder/"manifest.json").write_text(json.dumps(manifest))
            verify_revision(folder)
            before = (folder/"manifest.json").read_bytes()
            (folder/"data.json").write_bytes(b"{\"changed\":true}\n")
            with self.assertRaises(ValueError):
                verify_revision(folder)
            self.assertEqual(before,(folder/"manifest.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
