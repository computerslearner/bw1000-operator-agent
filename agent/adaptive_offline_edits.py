"""Offline-only restricted edit replay. Never imported by the active trial controller."""
import ast
import copy
import hashlib

if __package__:
    from .adaptive_policy import require
    from .raw_edit import validate
else:
    from adaptive_policy import require
    from raw_edit import validate

TILES = frozenset(('block_m', 'block_n', 'block_k'))
BRIDGE = '#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16\n'


def _build(raw):
    builds = [n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == 'build']
    if len(builds) != 1:
        raise ValueError('one original build required')
    build = builds[0]
    kernels = [n for n in ast.walk(build) if isinstance(n, ast.FunctionDef)
               and any(ast.unparse(d) == 'T.prim_func' for d in n.decorator_list)]
    if len(kernels) != 1:
        raise ValueError('one inline prim_func required')
    return build, kernels[0]


def _tiles(build, kernel):
    used = {n.id for n in ast.walk(kernel) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    rows = []
    for n in build.body:
        if (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id in TILES & used and isinstance(n.value, ast.Constant)
                and type(n.value.value) is int and 1 <= n.value.value <= 256):
            name = n.targets[0].id
            writes = [v for v in ast.walk(build) if isinstance(v, ast.Name) and v.id == name
                      and isinstance(v.ctx, ast.Store)]
            if len(writes) != 1:
                raise ValueError('ambiguous host tile assignment')
            rows.append(n)
    return rows


def context(raw, task, shape, dims, verified_parent_sha256):
    require(task, shape, dims)
    if hashlib.sha256(raw.encode()).hexdigest() != verified_parent_sha256:
        raise ValueError('verified parent source hash mismatch')
    build, kernel = _build(raw)
    return dict(editable_host_tiles='\n'.join(ast.unparse(n) for n in _tiles(build, kernel)),
                editable_body='\n'.join(ast.unparse(n) for n in kernel.body),
                host_names=[n.targets[0].id for n in _tiles(build, kernel)],
                parent_sha256=verified_parent_sha256,
                note='offline only; integer tile assignments and kernel body are separate edit regions')


def _integer_assignments(code, names):
    tree = ast.parse(code)
    seen = set()
    for n in tree.body:
        if not (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id in names and n.targets[0].id not in seen
                and isinstance(n.value, ast.Constant) and type(n.value.value) is int
                and 1 <= n.value.value <= 256):
            raise ValueError('host edits permit only existing positive integer tile assignments')
        seen.add(n.targets[0].id)
    if seen != set(names):
        raise ValueError('host tile names changed')
    return tree.body


def _bridges(body):
    tree = ast.parse(body)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == 'T.import_source']
    return tree, calls


def _validate_kernel(parent, proposed, defaults):
    old, original = _bridges(parent)
    tree, current = _bridges(proposed)
    def fixed(c):
        return (len(c.args) == 1 and not c.keywords and isinstance(c.args[0], ast.Constant)
                and c.args[0].value == BRIDGE)
    # The hash-verified parent is the only bridge authority. No new or altered C source.
    if (len(original) > 1 or not all(fixed(c) for c in original) or len(current) != len(original)
            or not all(fixed(c) for c in current)
            or [ast.get_source_segment(parent, c) for c in original]
            != [ast.get_source_segment(proposed, c) for c in current]):
        raise ValueError('MMAC bridge must remain verbatim from the verified parent')
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.With):
        raise ValueError('one kernel context required')
    launch = tree.body[0].items[0].context_expr
    if not isinstance(launch, ast.Call) or ast.unparse(launch.func) != 'T.Kernel':
        raise ValueError('one kernel launch required')
    threads = next((k.value for k in launch.keywords if k.arg == 'threads'), ast.Constant(value=128))
    count = threads.value if isinstance(threads, ast.Constant) else defaults.get(threads.id) if isinstance(threads, ast.Name) else None
    if original and (type(count) is not int or count < 64 or count % 64):
        raise ValueError('incompatible with current Wave64 MMAC path: threads must be a known positive multiple of 64')
    # Strip only the verified, unchanged direct expression for generic DSL validation.
    class Strip(ast.NodeTransformer):
        def visit_Expr(self, n):
            if isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == 'T.import_source':
                return None
            return self.generic_visit(n)
    validate(ast.unparse(Strip().visit(copy.deepcopy(tree))))
    return tree


def _schedule_ast(code):
    class Erase(ast.NodeTransformer):
        def visit_Constant(self, n):
            return ast.Constant(value=0) if type(n.value) is int else n
        def visit_keyword(self, n):
            if n.arg in ('threads', 'num_stages'):
                if not isinstance(n.value, (ast.Name, ast.Constant)):
                    raise ValueError('launch schedule must be a name or integer')
                return ast.keyword(arg=n.arg, value=ast.Constant(value=0))
            return self.generic_visit(n)
    return ast.dump(Erase().visit(ast.parse(code)), include_attributes=False)


def replay(raw, task, shape, dims, proposal, verified_parent_sha256):
    """Render but never execute/compile. All non-target shapes call the unchanged G0."""
    ctx = context(raw, task, shape, dims, verified_parent_sha256)
    if proposal['action'] != 'schedule' or not 1 <= len(proposal['edits']) <= 2:
        raise ValueError('offline replay supports bounded schedule edits only')
    host, body = ctx['editable_host_tiles'], ctx['editable_body']
    for e in proposal['edits']:
        if set(e) != {'old', 'new'} or not e['old']:
            raise ValueError('invalid edit')
        matches = [label for label, code in (('host', host), ('kernel', body)) if code.count(e['old']) == 1]
        if len(matches) != 1:
            raise ValueError('edit must uniquely match one explicit region')
        if matches[0] == 'host':
            host = host.replace(e['old'], e['new'], 1)
        else:
            body = body.replace(e['old'], e['new'], 1)
    assignments = _integer_assignments(host, ctx['host_names'])
    if _schedule_ast(ctx['editable_body']) != _schedule_ast(body):
        raise ValueError('schedule changed kernel computation')
    build, _ = _build(raw)
    defaults = {a.arg: v.value for a, v in zip(build.args.kwonlyargs, build.args.kw_defaults)
                if isinstance(v, ast.Constant) and type(v.value) is int}
    tree = _validate_kernel(ctx['editable_body'], body, defaults)
    if ast.dump(ast.parse(host + '\n' + body)) == ast.dump(ast.parse(ctx['editable_host_tiles'] + '\n' + ctx['editable_body'])):
        raise ValueError('unchanged normalized AST')
    if any(n.name.startswith('_adaptive_offline_') for n in ast.walk(ast.parse(raw)) if isinstance(n, ast.FunctionDef)):
        raise ValueError('reserved wrapper name')
    variant = copy.deepcopy(build)
    variant.name = '_adaptive_offline_variant'
    values = {n.targets[0].id: n.value for n in assignments}
    for n in _tiles(variant, _build(raw)[1]):
        n.value = copy.deepcopy(values[n.targets[0].id])
    kernel = next(n for n in ast.walk(variant) if isinstance(n, ast.FunctionDef)
                  and any(ast.unparse(d) == 'T.prim_func' for d in n.decorator_list))
    kernel.body = tree.body
    parent = ast.parse(raw)
    next(n for n in parent.body if isinstance(n, ast.FunctionDef) and n.name == 'build').name = '_adaptive_offline_fallback'
    parent.body.append(variant)
    parent.body.extend(ast.parse(f'''def build(*dims, block=256, threads=128):
    if dims == {tuple(dims)!r}:
        return _adaptive_offline_variant(*dims, block=block, threads=threads)
    return _adaptive_offline_fallback(*dims, block=block, threads=threads)
''').body)
    source = ast.unparse(ast.fix_missing_locations(parent)) + '\n'
    ast.parse(source)
    return dict(source=source, context=ctx, edited_host_tiles=host, edited_body=body,
                target_only=True, compiled=False, executed=False, performance_claim=False)
