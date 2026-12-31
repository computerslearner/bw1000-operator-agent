"""Regression for false negative fp64_status on a compiled reduction template."""
import hashlib
from unittest import TestCase
from unittest.mock import patch

from analysis.hip_forge_precision import bind_text, opcode_counts


class TestPrecisionEvidence(TestCase):
    def test_dead_helpers_metadata_and_64_bit_addressing(self):
        asm = """helper_f64:
        s_mov_b64 s[0:1], 0
        v_add_f32_e32 v3, v4, v5 ; v_add_f64
        s_endpgm
        .fp64_status: 0"""
        self.assertEqual(opcode_counts(asm), {"f32": {"v_add_f32_e32": 1}, "f64": {}})
        for text in ("", ".include \"foreign.s\"\n" + asm, asm.replace("s_endpgm", "")):
            with self.assertRaises(ValueError):
                opcode_counts(text)

    @patch("analysis.hip_forge_precision._executable_digest", side_effect=lambda image: image[-4:])
    def test_static_evidence_requires_both_executable_matches(self, _):
        asm = "v_cvt_f64_f32_e32 v[1:2], v4\nv_add_f64 v[1:2], v[1:2], v[3:4]\ns_endpgm"
        graph = {"elf_sha256": [hashlib.sha256(b"elf-code").hexdigest()], "text_sha256": [b"code"],
                 "resources": {"fp64_status": 0}}
        evidence = bind_text(b"elf-code", asm, b"asm-code", graph)
        self.assertEqual(evidence["metadata_fp64_status"], 0)
        self.assertEqual(evidence["static"]["f64"], {"v_add_f64": 1, "v_cvt_f64_f32_e32": 1})
        for binary, obj in ((b"elf-code", b"asm-fake"), (b"bad-code", b"asm-code")):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                bind_text(binary, asm, obj, graph)
