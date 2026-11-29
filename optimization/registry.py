"""Versioned optimization bindings loaded from the trusted task catalog."""
import importlib
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Mapping

from runner.task_registry import read_catalog

COMPONENTS = frozenset(("candidate_space", "analyzer", "profile_parser", "selector", "backend"))
_EXTENSIONS = {}


@dataclass(frozen=True)
class TaskExtension:
    task_key: str
    version: int
    components: Mapping[str, str | Callable | None]

    def resolve(self, kind):
        if kind not in COMPONENTS:
            raise ValueError("unknown task component: " + str(kind))
        target = self.components[kind]
        if target is None:
            return None
        if isinstance(target, str):
            if kind == "backend" and target == "hcu":
                target = "optimization.backends:hcu"
            module, attribute = target.split(":")
            target = getattr(importlib.import_module(module), attribute)
        if not callable(target):
            raise TypeError("task component must be callable: " + kind)
        return target


def extension(task_key, version, components):
    if not isinstance(task_key, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,79}", task_key):
        raise ValueError("invalid task extension key")
    if type(version) is not int or version != 1:
        raise ValueError("unsupported task extension version")
    if not isinstance(components, dict) or set(components) != COMPONENTS:
        raise ValueError("missing or unknown task component binding")
    for kind, target in components.items():
        if isinstance(target, str):
            if kind == "backend" and target == "hcu":
                continue
            if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", target):
                raise ValueError("component binding must be module:attribute")
        elif target is not None and not callable(target):
            raise TypeError("component binding must be an entrypoint or callable")
    return TaskExtension(task_key, version, MappingProxyType(dict(components)))


def register_task_extension(task_key, *, version=1, replace=False, **components):
    if task_key in registered_extensions() and not replace:
        raise ValueError("task extension already registered: " + task_key)
    value = extension(task_key, version, components)
    _EXTENSIONS[task_key] = value
    return value


def get_task_extension(task_key):
    if not isinstance(task_key, str):
        raise ValueError("task has no registered extension")
    if task_key in _EXTENSIONS:
        return _EXTENSIONS[task_key]
    record = read_catalog().get(task_key)
    if record is None or "optimization" not in record:
        raise ValueError("task has no registered extension: " + task_key)
    binding = record["optimization"]
    if set(binding) != {"version", "components"}:
        raise ValueError("invalid optimization extension fields")
    return extension(task_key, binding["version"], binding["components"])


def registered_extensions():
    return tuple(dict.fromkeys([k for k, r in read_catalog().items() if "optimization" in r] + list(_EXTENSIONS)))


def resolve_task_component(task_key, kind):
    return get_task_extension(task_key).resolve(kind)
