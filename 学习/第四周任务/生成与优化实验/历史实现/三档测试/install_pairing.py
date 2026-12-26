"""Install the experiment's trusted timing extensions in its isolated runner."""

from pathlib import Path

from runner.contract import ROOT


def add_fresh_inputs(source):
    if '--learning-seed' in source:
        return source
    replacements = [
        ('learning_reference=None):', 'learning_reference=None, learning_seed=None):'),
        ('"learning_reference": learning_reference}',
         '"learning_reference": learning_reference, "learning_seed": learning_seed, "learning_inputs": {}}'),
        ('                inputs = saved_inputs(task, row)', '''                inputs = saved_inputs(task, row)
                if learning_seed is not None:
                    from runner.weekly import tensor_hash
                    inputs = tuple(v.to("cuda") for v in task.reference.make_inputs({**row, "seed":learning_seed}))
                    result["learning_inputs"][row["shape_id"]] = {
                        "seed":learning_seed, "input_sha256":tensor_hash(*inputs)}'''),
        ('    parser.add_argument("--shape-id")',
         '    parser.add_argument("--shape-id")\n    parser.add_argument("--learning-seed", type=int)'),
        ('learning_reference=args.learning_reference)',
         'learning_reference=args.learning_reference, learning_seed=args.learning_seed)'),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f'Unexpected fresh-input location near {old!r}')
        source = source.replace(old, new)
    return source


def add_semantic_checks(source):
    if 'def learning_checked_call(' in source:
        return source
    source=source.replace('**check_observed_call(', '**learning_checked_call(')
    helper='''def learning_checked_call(task, kernels, row, inputs, tolerance):
    result = check_observed_call(task, kernels, row, inputs, tolerance)
    if task.key == "softmax_v1" and result["status"] == "provisional_pass":
        from runner.weekly import make_timed_calls
        output = make_timed_calls(task, kernels, row, inputs)[1]()
        deviation = float((output.float().sum(dim=-1) - 1).abs().max())
        nonnegative = bool((output >= 0).all())
        result["row_normalization"] = {"max_abs_sum_error":deviation,
            "limit":1e-3,"nonnegative":nonnegative}
        if deviation > 1e-3 or not nonnegative:
            result.update(status="numeric_fail",reason="row_normalization")
    return result


'''
    marker='def validate_pair('
    assert source.count(marker)==1
    return source.replace(marker,helper+marker)


def install():
    assert ROOT.name == 'week4-generation-harness-20261212'
    path = ROOT / 'runner/compare.py'
    original = path.read_text()
    if 'learning_reference' in original:
        revised = add_semantic_checks(add_fresh_inputs(original))
        compile(revised, str(path), 'exec')
        if revised != original:
            path.write_text(revised)
        return
    source = original
    edits = [
        ('experiment="threads", registry=None, run_id=None):',
         'experiment="threads", registry=None, run_id=None, learning_reference=None):'),
        ('        rows = [row for row in rows if row["shape_id"] == shape_id]\n        if not rows:',
         '''        selected = set(shape_id.split(','))
        rows = [row for row in rows if row["shape_id"] in selected]
        if selected != {row["shape_id"] for row in rows}:'''),
        ('        "device_before": device_snapshot()}',
         '        "device_before": device_snapshot(), "learning_reference": learning_reference}'),
        ('                prepared.append((row, calls))', '''                if learning_reference:
                    from runner.weekly import check_regular_call
                    reference = task.reference.reference
                    observed = check_regular_call(task, reference, inputs, **tolerance)
                    checks.append({"shape_id":row["shape_id"], "implementation":"pytorch", **observed})
                    calls[0] = lambda values=inputs: reference(*values)
                    if learning_reference == "pytorch-self":
                        calls[1] = calls[0]
                if experiment == "source-bundle" and task.key in ("reduce_sum_v1", "softmax_v1"):
                    from runner.learning_checks import probes
                    for label, test_inputs in probes(task.key, inputs[0]):
                        for index, compiled in enumerate(kernels):
                            checks.append({"shape_id":row["shape_id"], "implementation":f"source-{index}",
                                "case":label, **check_observed_call(task, compiled, row, test_inputs, tolerance)})
                prepared.append((row, calls))'''),
        ('    parser.add_argument("--shape-id")',
         '    parser.add_argument("--shape-id")\n    parser.add_argument("--learning-reference", choices=("pytorch", "pytorch-self"))'),
        ('                           experiment=args.experiment, registry=registry, run_id=args.run_id)',
         '                           experiment=args.experiment, registry=registry, run_id=args.run_id,\n                           learning_reference=args.learning_reference)'),
    ]
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError(f'Unexpected comparison source near {old!r}')
        source = source.replace(old, new)
    source = add_semantic_checks(add_fresh_inputs(source))
    compile(source, str(path), 'exec')
    path.write_text(source)
    (ROOT / 'runner/learning_checks.py').write_text('''import torch


def probes(task, x):
    tail = torch.zeros_like(x)
    tail[:, -1] = 4.0 if task == "softmax_v1" else 1.0
    yield "tail", (tail,)
    yield "constant", (torch.ones_like(x),)
    if task == "reduce_sum_v1":
        x = torch.zeros_like(x)
        x[:, ::2] = 16.0
        x[:, 1::2] = -16.0
        x[:, -1] = 0.5
        yield "cancellation", (x,)
''')


if __name__ == '__main__':
    install()
