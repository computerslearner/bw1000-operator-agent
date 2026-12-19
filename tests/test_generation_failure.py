import unittest

from agent.generation_failure import classify_failure, terminal_record


class GenerationFailureTests(unittest.TestCase):
    def test_docker_image_failure_is_infrastructure_blocked(self):
        error = RuntimeError("No such image: sha256:deadbeef")
        self.assertEqual(classify_failure(error, stage="evaluate"), "infrastructure_blocked")

    def test_compile_error_is_candidate_invalid(self):
        error = NameError("name 'i' is not defined")
        self.assertEqual(classify_failure(error, stage="evaluate"), "candidate_invalid")

    def test_missing_model_response_remains_unknown(self):
        self.assertEqual(classify_failure(RuntimeError("timeout"), stage="generate", unknown_response=True),
                         "model_result_unknown")

    def test_terminal_record_keeps_evidence_and_class(self):
        row = terminal_record(candidate_id="c", status="infrastructure_blocked",
                              stage="evaluate", evidence={"run": "r"})
        self.assertEqual(row["failure_class"], "infrastructure_blocked")
        self.assertEqual(row["evidence"], {"run": "r"})


if __name__ == "__main__":
    unittest.main()
