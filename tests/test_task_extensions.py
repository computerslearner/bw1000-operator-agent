import unittest

from optimization.candidate_spaces import configurations, empty
from optimization.registry import (
    get_task_extension,
    register_task_extension,
    registered_extensions,
    resolve_task_component,
)


class TaskExtensionTests(unittest.TestCase):
    def test_all_existing_tasks_have_the_same_extension_contract(self):
        expected = {
            "candidate_space", "analyzer", "profile_parser", "selector", "backend"
        }
        self.assertEqual(
            set(registered_extensions()),
            {
                "add_relu_fp16_v1", "reduce_sum_v1", "softmax_v1", "rmsnorm_v1",
                "matmul_v1", "residual_rmsnorm_v1", "matmul_bias_silu_v1",
                "layernorm_compat_v1", "silu_fp16_dev_v1",
            },
        )
        for task in registered_extensions():
            extension = get_task_extension(task)
            self.assertEqual(set(extension.components), expected)
            self.assertTrue(callable(resolve_task_component(task, "candidate_space")))
            analyzer = resolve_task_component(task, "analyzer")
            self.assertTrue(analyzer is None or callable(analyzer))
            self.assertEqual(extension.resolve("backend").name, "hcu")

    def test_fusion_spaces_keep_the_existing_cardinality(self):
        self.assertEqual(len(tuple(configurations("residual_rmsnorm_v1"))), 18)
        self.assertEqual(len(tuple(configurations("matmul_bias_silu_v1"))), 108)
        self.assertEqual(empty("reduce_sum_v1"), ())

    def test_new_task_can_register_an_extension_without_core_changes(self):
        register_task_extension(
            "synthetic_task",
            candidate_space="optimization.candidate_spaces:empty",
            analyzer="analysis.fusion_liveness:features",
            profile_parser="runner.profile:analyze_profile",
            selector="optimization.shape_selection:select",
            backend="hcu",
        )
        self.addCleanup(lambda: get_task_extension("synthetic_task") and
                        __import__("optimization.registry", fromlist=["_EXTENSIONS"])._EXTENSIONS.pop("synthetic_task", None))
        self.assertEqual(resolve_task_component("synthetic_task", "candidate_space")("synthetic_task"), ())
