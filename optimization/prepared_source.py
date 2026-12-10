"""Public inference entry for a registered source compiled to a device package.

Build once with ``python -m optimization.prepared_source build ...``. In a new
process call prepare(task, candidate_id, package, *inputs), then invoke the
returned zero-argument callable. In-place input updates remain visible. Setup
and compilation are outside steady-state timing; each invocation allocates its
normal output and every graph workspace and launches the complete computation.
"""
import argparse
import json
from pathlib import Path


def validate_package(package, manifest_sha256, plan=None):
    if package.get('manifest') != manifest_sha256:
        raise ValueError('package manifest differs from registered source')
    if plan is not None and package.get('plan') != plan:
        raise ValueError('package plan differs from requested plan')


def bind_graph(row, inputs):
    import torch
    from runner.device_package import LaunchGraph, prepare_launch
    if any(v.requires_grad for v in inputs):
        raise ValueError('prepared calls require inference inputs')
    actual = [[list(v.shape), str(v.dtype).split('.')[-1]] for v in inputs]
    if actual != row['io'][:-1] or any(not v.is_contiguous() for v in inputs):
        raise ValueError('inputs differ from compiled shapes, dtypes or layout')
    if len({v.device for v in inputs}) != 1:
        raise ValueError('inputs must be on one device')
    values = tuple(v.detach() for v in inputs)
    launch = prepare_launch(LaunchGraph(row['graph'], row['io']))
    shape, dtype = row['io'][-1]
    def call():
        output = torch.empty(shape, device=values[0].device, dtype=getattr(torch, dtype))
        launch(*values, output)
        return output
    return call


def prepare(task, candidate_id, package_path, *inputs, plan=None):
    import torch
    from optimization.candidates import CandidateStore
    from runner.device import verify_assigned_device
    from runner.task_registry import get_task_adapter
    adapter = get_task_adapter(task)
    candidate = CandidateStore().load(candidate_id, task_key=task,
                                      task_hash=adapter.contract_descriptor()['task_hash'])
    package = json.loads(Path(package_path).read_bytes())
    validate_package(package, candidate.manifest_sha256, plan)
    adapter.task.reference.validate_inputs(*inputs)
    if inputs[0].device.type != 'cuda' or torch.cuda.device_count() != 1:
        raise ValueError('bind one explicitly assigned BW1000 device')
    verify_assigned_device()
    if task.startswith('matmul'):
        if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction:
            raise ValueError('disable reduced-precision matrix modes for this numerical contract')
        shape = (inputs[0].shape[0], inputs[1].shape[1], inputs[0].shape[1])
    else:
        shape = tuple(inputs[0].shape)
    key = 'x'.join(map(str, shape))
    if key not in package['cases']:
        raise ValueError('shape not built; reconstruct package before prepare')
    return bind_graph(package['cases'][key], inputs)


def build(task, candidate_id, shapes, directory, *, threads=128, block=256, slot=None):
    import torch
    from contextlib import nullcontext
    from optimization.candidates import CandidateStore
    from optimization.device_worker import compile_package
    from optimization.jobs import device_slot
    from runner.device import verify_assigned_device
    from runner.task_registry import get_task_adapter
    adapter = get_task_adapter(task)
    candidate = CandidateStore().load(candidate_id, task_key=task,
                                      task_hash=adapter.contract_descriptor()['task_hash'])
    cases = {}
    for shape in shapes:
        if len(shape) != len(adapter.task.dimensions) or any(type(v) is not int or v <= 0 for v in shape):
            raise ValueError('invalid task shape axes')
        values = adapter.task.reference.make_inputs(dict(zip(adapter.task.dimensions, shape), pattern='zeros', seed=0))
        io = [[list(v.shape), str(v.dtype).split('.')[-1]] for v in values]
        io.append([list(adapter.task.output_shape(values)), adapter.task.output_dtype])
        key = 'x'.join(map(str, shape))
        cases[key] = dict(key=key, shape=list(shape), io=io)
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    device = verify_assigned_device()
    with (device_slot(wait_seconds=900) if slot is None else nullcontext(slot)) as lock:
        return compile_package(folder/'compile', candidate,
            dict(plan=dict(block=block, threads=threads), device=device), 600, lock,
            cases=cases, cache_root=folder/'packages')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build'])
    parser.add_argument('--task', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--shape', nargs='+', type=int, required=True)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=128)
    parser.add_argument('--block', type=int, default=256)
    args = parser.parse_args()
    path = build(args.task, args.candidate, [args.shape], args.directory,
                 threads=args.threads, block=args.block)
    print(json.dumps({'package':str(path)}))


if __name__ == '__main__':
    main()
