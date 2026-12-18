import unittest

from agent.controller_v2 import schema as proposal_schema
from agent.schema_compat import (SchemaCompatibilityError, compatibilize_schema,
                                  schema_hash, validate_proposal_contract,
                                  validate_schema_compat)
from analysis.engineering_repair_probe import schema as probe_schema


class SchemaCompatibilityTests(unittest.TestCase):
    def test_old_xgrammar_array_schema_is_rejected_with_path(self):
        old = {"type": "object", "properties": {"waves": {"type": "array", "minItems": 2, "maxItems": 2}}}
        with self.assertRaisesRegex(SchemaCompatibilityError, r"properties\.waves.*items"):
            validate_schema_compat(old)

    def test_compatibility_transform_adds_items_and_records_hashes(self):
        old = {"type": "object", "properties": {"waves": {"type": "array", "minItems": 2, "maxItems": 2}}}
        fixed, change = compatibilize_schema(old)
        validate_schema_compat(fixed)
        self.assertNotEqual(change["before_sha256"], change["after_sha256"])
        self.assertEqual(fixed["properties"]["waves"]["items"], {"type": "number"})
        self.assertEqual(change["before_sha256"], schema_hash(old))

    def test_fixed_layernorm_and_matmul_proposal_schemas_keep_contract_guards(self):
        for value in (proposal_schema(), probe_schema("layernorm_compat_v1"), probe_schema("matmul_v1")):
            fixed, _ = compatibilize_schema(value)
            validate_schema_compat(fixed)
            validate_proposal_contract(fixed)
            required = set(fixed["required"])
            self.assertTrue({"hardware_evidence_ids", "resource_prediction", "expected_schedule_delta"}.issubset(required))
            edit_required = set(fixed["properties"]["edits"]["items"].get("required", []))
            self.assertTrue({"old_hash", "expected_match_count"}.issubset(edit_required))

    def test_prefix_items_minimum_is_checked(self):
        bad = {"type": "array", "prefixItems": [{"type": "string"}], "minItems": 2}
        with self.assertRaisesRegex(SchemaCompatibilityError, "minItems"):
            validate_schema_compat(bad)


if __name__ == "__main__":
    unittest.main()
