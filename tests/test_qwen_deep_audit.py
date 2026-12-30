from copy import deepcopy
import unittest
from unittest.mock import patch

from scripts.audit_qwen_deep import (
    ARCHIVE, SPEC, TASK, audit_repair, audit_stage, check_full, check_pair, read, verify_scope,
)


class DeepAuditTests(unittest.TestCase):
    def test_existing_competitions_and_policy(self):
        seen = set()
        self.assertFalse(audit_repair(ARCHIVE / "reduce", seen)["whole_wave_eligible"])
        first = audit_stage(ARCHIVE / "matrix", "matrix", seen)
        edge = audit_stage(ARCHIVE / "edge", "edge", seen, first)
        self.assertEqual(edge["main"]["mixed"]["ge_1_5"], 10)
        self.assertTrue(edge["confirmed"])
        self.assertEqual(len(seen), 149)

    def test_forbid_reused_or_modified_windows(self):
        p = ARCHIVE / "matrix"
        groups = read(p / "plan.json")["groups"]
        seen = set()
        folder = p / "direct16"
        check_pair(folder, groups, seen)
        with self.assertRaisesRegex(ValueError, "reused"):
            check_pair(folder, groups, seen)
        w = read(folder / "windows.json")
        w[2]["summary"]["shapes"]["M04"]["speedup"] *= 2
        with patch("scripts.audit_qwen_deep.read", return_value=w):
            with self.assertRaisesRegex(ValueError, "paired ratio"):
                check_pair(folder, groups, set())

    def test_reject_partial_samples_or_wrong_route(self):
        p = ARCHIVE / "edge"
        ref = read(p / "reference.json")
        records = read(p / "readout.json")
        records["parent"]["shapes"]["M04"]["candidate_wall_group_mean_us"]["n"] -= 1
        with self.assertRaisesRegex(ValueError, "sample protocol"):
            check_full(p, "parent", SPEC, TASK, ref, records, set())
        other = deepcopy(ref)
        other["shapes"]["S02"]["source"] = "different"
        with self.assertRaisesRegex(ValueError, "source change"):
            verify_scope(ref, other, {"irrelevant": ["S01"]})
