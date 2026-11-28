"""Extensible task component registry with versioned bindings."""
import importlib
from dataclasses import dataclass
from typing import Any


_COMPONENTS = ("candidate_space", "analyzer", "profile_parser", "selector", "backend")


@dataclass(frozen=True)
class TaskExtension:
    task_key: str
    version: int
    components: dict

    def resolve(self, kind):
        if kind not in _COMPONENTS:
            raise ValueError("unknown task component: " + str(kind))
        target = self.components.get(kind)
        if target is None:
            return None
        if isinstance(target, str):
            module_name, separator, attribute = target.partition(":")
            if kind == "backend" and not separator:
                return target
            if not separator or not module_name or not attribute:
                raise ValueError("component binding must be module:attribute")
            module = importlib.import_module(module_name)
            value = getattr(module, attribute)
        else:
            value = target
        if kind != "backend" and not callable(value):
            raise TypeError("task component is not callable: " + kind)
        return value


def _validate(task_key, components, version):
    if not isinstance(task_key, str) or not task_key:
        raise ValueError("task key must be non-empty")
    if type(version) is not int or version < 1:
        raise ValueError("extension version must be a positive integer")
    if not isinstance(components, dict) or any(key not in _COMPONENTS for key in components):
        raise ValueError("unknown task component binding")
    for key, value in components.items():
        if value is not None and not isinstance(value, str) and not callable(value):
            raise TypeError("component binding must be an entrypoint or callable: " + key)


def register_task_extension(task_key, *, version=1, replace=False, **components):
    _validate(task_key, components, version)
    if task_key in _EXTENSIONS and not replace:
        raise ValueError("task extension already registered: " + task_key)
    _EXTENSIONS[task_key] = TaskExtension(task_key, version, dict(components))
    return _EXTENSIONS[task_key]


def get_task_extension(task_key):
    try:
        return _EXTENSIONS[task_key]
    except KeyError as error:
        raise ValueError("task has no registered extension: " + str(task_key)) from error


def registered_extensions():
    return tuple(_EXTENSIONS)


def resolve_task_component(task_key, kind):
    return get_task_extension(task_key).resolve(kind)


_EXTENSIONS = {}


def _register_defaults():
    for key in (
        "add_relu_fp16_v1", "reduce_sum_v1", "softmax_v1", "rmsnorm_v1",
        "matmul_v1", "residual_rmsnorm_v1", "matmul_bias_silu_v1",
        "layernorm_compat_v1",
    ):
        register_task_extension(
            key,
            candidate_space="optimization.candidate_spaces:empty",
            analyzer="analysis.fusion_liveness:features",
            profile_parser="runner.profile:analyze_profile",
            selector="optimization.shape_selection:select",
            backend="hcu",
        )
    for key in ("residual_rmsnorm_v1", "matmul_bias_silu_v1"):
        register_task_extension(
            key,
            replace=True,
            candidate_space="optimization.candidate_spaces:configurations",
            analyzer="analysis.fusion_liveness:features",
            profile_parser="runner.profile:analyze_profile",
            selector="optimization.shape_selection:select",
            backend="hcu",
        )


_register_defaults()
