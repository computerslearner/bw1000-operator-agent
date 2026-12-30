"""Trusted executable tasks and their contract, source and worker bindings."""
import importlib
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from runner.contract import ROOT, TASK_ID, hash_files, load_task


@dataclass(frozen=True)
class TaskAdapter:
    key: str
    task_id: str
    default_source: str
    module: str = None
    api_version: int = 1

    @property
    def directory(self):
        return ROOT / 'tasks' / self.key

    @property
    def task(self):
        if self.module is None:
            return None
        task = importlib.import_module(self.module).TASK
        if task.key != self.key or task.task_id != self.task_id:
            raise ValueError('adapter metadata differs from the registered task')
        return task

    @property
    def metadata(self):
        if self.module is None:
            return {'task_id': self.task_id}
        task = self.task
        return {'task_id': self.task_id, 'task_key': self.key,
                'spec_version': task.spec_version, 'numeric_profile': task.numeric_profile}

    def _shape_spec_path(self, shape_spec):
        if shape_spec is None:
            return None
        raw = Path(shape_spec)
        path = (ROOT / raw).resolve() if not raw.is_absolute() else raw.resolve()
        allowed = {
            "thesis_dev_v2_shapes.json",
            "paired_agent_holdout_v1.json",
            "hip_v7_pilot_holdout_v1.json",
            "hip_v7_formal_holdout_v1.json",
            "hip_generalization_development_check_v1.json",
        }
        if not path.is_relative_to((ROOT / "configs").resolve()) or path.name not in allowed:
            raise ValueError("shape specification must be a registered project config")
        return path

    def contract_hash(self, shape_spec=None):
        # Only declared contract files participate.  Python bytecode caches and
        # saved inputs are runtime artefacts and would otherwise make the task
        # hash differ between Windows and BW1000 after an import.
        stable_files = [
            p for p in self.directory.iterdir()
            if p.is_file() and p.suffix.lower() in {".py", ".json", ".md"}
        ]
        # ``runner.contract.hash_files`` preserves the host path separator for
        # legacy evidence.  Task contracts are shared by Windows preparation
        # and Linux execution, so normalize the relative path here.
        base_digest = hashlib.sha256()
        for path in sorted(stable_files, key=lambda item: item.relative_to(ROOT).as_posix()):
            base_digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
            base_digest.update(path.read_bytes())
        base = base_digest.hexdigest()
        path = self._shape_spec_path(shape_spec)
        if path is None:
            return base
        from optimization.shape_registry import load_shape_spec, shape_set_digest
        spec = load_shape_spec(path)
        if self.key not in {row["task_key"] for row in spec["tasks"]}:
            raise ValueError("shape specification has no entry for this task")
        binding = base + "\n" + shape_set_digest(spec)
        if self.key in {"reduce_sum_v1", "softmax_v1"}:
            from optimization.v2_contract import special_cases
            binding += "\n" + json.dumps(special_cases(self.key, spec), sort_keys=True)
        return hashlib.sha256(binding.encode("ascii")).hexdigest()

    def load_contract(self, scope='dcu', *, engineering=None, shape_spec=None):
        if scope not in ('dcu', 'all'):
            raise ValueError('scope must be dcu or all')
        if self.module is None:
            return load_task()
        from runner.weekly import load_contract
        path = self._shape_spec_path(shape_spec)
        return load_contract(self.task, scope, engineering=engineering,
                             shape_spec=str(path) if path is not None else None)

    def validate_request(self, request):
        if request.get('task_key', TASK_ID) != self.key:
            raise ValueError('worker request differs from the registered task')
        shape_spec = request.get("shape_spec")
        self.load_contract(request.get("scope", "dcu"), engineering=request.get("engineering_context"), shape_spec=shape_spec)
        contract_hash = self.contract_hash(shape_spec)
        if request.get('task_hash') != contract_hash:
            raise ValueError('task contract changed or request is bound to another task')

    def run_request(self, request_path):
        request = json.loads(request_path.read_text())
        self.validate_request(request)
        if self.module is None:
            from runner.worker import run_legacy
            return run_legacy(request_path)
        from runner.weekly import run_request
        return run_request(self.task, request_path)

    def contract_descriptor(self, scope="all"):
        rows, policy = self.load_contract(scope)
        task = self.task
        return {
            "adapter_version": self.api_version, "task_key": self.key, **self.metadata,
            "task_hash": self.contract_hash(),
            "inputs": list(task.input_names) if task else ["a", "b"],
            "shape_axes": list(task.dimensions) if task else ["N"],
            "input_dtype": task.input_dtype if task else policy["dtype"],
            "output_dtype": task.output_dtype if task else policy["dtype"],
            "scope": scope, "checks": len(rows),
            "numeric_contract": task.precision_description if task else "float32 Add+ReLU",
            "tolerance": policy.get("tolerance", {k: policy.get(k) for k in ("atol", "rtol")}),
            "timing_protocol": policy.get("timing_protocol_id", policy.get("timing")),
        }

    def describe(self):
        task = self.task
        return {'task_key': self.key, **self.metadata,
                'default_source': self.default_source,
                'contract_path': str(self.directory.relative_to(ROOT)),
                'inputs': list(task.input_names) if task else ['a', 'b'],
                'shape_axes': list(task.dimensions) if task else ['N'],
                'output': 'row_sum_keepdim' if task and task.row_output else 'input_shape',
                'dtype': task.input_dtype if task else 'float32', 'scopes': ['dcu', 'all'],
                'execution': 'weekly-f32' if task else 'legacy-add-relu'}


def read_catalog():
    data = json.loads((ROOT / "tasks/task_catalog.json").read_text())
    if not isinstance(data, dict) or set(data) != {"schema_version", "tasks"} or data["schema_version"] != "1.0":
        raise ValueError("unsupported task catalog version or fields")
    if not isinstance(data["tasks"], list):
        raise ValueError("task catalog must contain a task list")
    if any(not isinstance(row, dict) for row in data["tasks"]):
        raise ValueError("task records must be objects")
    keys = [row.get("task_id") for row in data["tasks"]]
    if (any(not isinstance(k, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,79}", k) for k in keys)
            or len(set(keys)) != len(keys)):
        raise ValueError("invalid or duplicate task catalog keys")
    return {row["task_id"]: row for row in data["tasks"]}


def adapter_from_record(record):
    key = record["task_id"]
    if record.get("path") != "tasks/" + key:
        raise ValueError("catalog path differs from the registered task")
    binding = record.get("adapter")
    if not isinstance(binding, dict) or set(binding) != {"version", "task_id", "source", "module"}:
        raise ValueError("missing adapter fields or unknown adapter fields")
    if type(binding["version"]) is not int or binding["version"] != 1:
        raise ValueError("unsupported task adapter version")
    source, module = binding["source"], binding["module"]
    if not isinstance(binding["task_id"], str) or not binding["task_id"]:
        raise ValueError("task adapter needs a task identity")
    if (not isinstance(source, str) or not source.startswith("kernels/")
            or not (ROOT / source).resolve().is_relative_to((ROOT / "kernels").resolve())
            or not source.endswith(".py")):
        raise ValueError("task source escapes the kernel root")
    if module is not None and (not isinstance(module, str) or not re.fullmatch(
            r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", module)):
        raise ValueError("invalid task reference module")
    adapter = TaskAdapter(key, binding["task_id"], source, module, binding["version"])
    if not adapter.directory.resolve().is_relative_to((ROOT / "tasks").resolve()):
        raise ValueError("task directory escapes the registered task root")
    return adapter


def registered_task_keys():
    return tuple(key for key, row in read_catalog().items()
                 if row.get("status") in ("development_ready", "provisional_implemented"))


def get_task_adapter(task_key):
    if not isinstance(task_key, str):
        raise ValueError("unregistered evaluation task")
    record = read_catalog().get(task_key)
    if record is None:
        raise ValueError("unregistered evaluation task")
    if record.get("status") not in ("development_ready", "provisional_implemented"):
        raise ValueError("task is not executable")
    return adapter_from_record(record)
