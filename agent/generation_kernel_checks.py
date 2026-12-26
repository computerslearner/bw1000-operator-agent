"""Conservative precompiler diagnostics for model-generated TileLang PrimFuncs."""
import ast
import builtins
import symtable


def kernel_findings(source, filename, *, check_tile_fill=False, strict=False):
    tree = ast.parse(source, filename)
    symbols = symtable.symtable(source, filename, "exec")
    namespaces = {}
    def collect(table):
        for child in table.get_children():
            namespaces[child.get_name(), child.get_lineno()] = child
            collect(child)
    collect(symbols)
    aliases = {a.asname for n in tree.body if isinstance(n, ast.Import)
               for a in n.names if a.name == "tilelang.language" and a.asname}
    aliases.update(a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom)
                   and n.module == "tilelang" for a in n.names if a.name == "language")
    if not aliases:
        return []
    globals_defined = set(dir(builtins)) | {s.get_name() for s in symbols.get_symbols()
                                           if s.is_assigned() or s.is_imported() or s.is_namespace()}
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    def is_api(node, attr):
        return (isinstance(node, ast.Attribute) and node.attr == attr
                and isinstance(node.value, ast.Name) and node.value.id in aliases)
    def parallel(node):
        return isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and is_api(node.iter.func, "Parallel")
    findings = []
    suspicious_indices = {"i", "j", "k", "k0", "lane", "tx", "ty", "bx", "by"}
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or not any(is_api(d, "prim_func") for d in fn.decorator_list):
            continue
        scope = namespaces.get((fn.name, fn.lineno))
        if scope is None:
            continue
        nodes = list(fn.body)
        function_bound = {
            n.id for n in ast.walk(fn)
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))
        }
        function_bound.update(a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs)
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
                                 ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                continue
            nodes.extend(ast.iter_child_nodes(node))
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                name = node.value.id
                if name not in globals_defined and scope.lookup(name).is_global():
                    findings.append((node.lineno, "unbound_buffer", name))
            if isinstance(node, ast.With) and any(
                    isinstance(item.context_expr, ast.Call)
                    and is_api(item.context_expr.func, "Parallel")
                    for item in node.items):
                if strict:
                    findings.append((node.lineno, "parallel_context_manager",
                                     "T.Parallel must be used as a for-loop iterator with explicit loop bindings"))
            if isinstance(node, ast.Call) and any(is_api(node.func, name) for name in ("clear", "fill")):
                parent = parents[node]
                while parent is not fn:
                    if parallel(parent):
                        if check_tile_fill or strict:
                            findings.append((node.lineno, "tile_fill_inside_parallel",
                                f"whole-tile {node.func.attr} inside elementwise loop on line {parent.lineno}; move tile initialization outside or initialize the owned scalar"))
                        break
                    parent = parents[parent]
            if strict and isinstance(node, ast.Call) and any(
                    is_api(node.func, name) for name in ("alloc_fragment", "alloc_shared")):
                parent = parents[node]
                while parent is not fn:
                    if parallel(parent):
                        findings.append((node.lineno, "fragment_allocation_inside_parallel",
                                         f"{node.func.attr} allocates a whole tile inside elementwise loop on line {parent.lineno}; allocate it outside the parallel body"))
                        break
                    parent = parents[parent]
            if parallel(node):
                if strict:
                    loop_targets = {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
                    loaded = {n.id for n in ast.walk(node)
                              if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
                    for name in sorted((loaded & suspicious_indices) - function_bound - loop_targets):
                        findings.append((node.lineno, "unbound_parallel_index", name))
                guards = []
                parent = parents[node]
                while parent is not fn:
                    if isinstance(parent, ast.If):
                        guards.append(parent.test)
                    if parallel(parent):
                        lanes = {n.id for n in ast.walk(parent.target) if isinstance(n, ast.Name)}
                        # Track straight-line aliases of the outer lane in its body before the inner loop.
                        for stmt in parent.body:
                            if stmt.lineno >= node.lineno or not isinstance(stmt, ast.Assign):
                                continue
                            if any(isinstance(n, ast.Name) and n.id in lanes for n in ast.walk(stmt.value)):
                                lanes.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
                            else:
                                lanes.difference_update(t.id for t in stmt.targets if isinstance(t, ast.Name))
                        inner_reads = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
                        loop_targets = {n.id for n in ast.walk(parent.target) if isinstance(n, ast.Name)}
                        if node in parent.body and (lanes - loop_targets) & inner_reads:
                            findings.append((node.lineno, "binding_between_parallel_loops", f"outer loop on line {parent.lineno}"))
                        if any(isinstance(n, ast.Name) and n.id in lanes for test in guards for n in ast.walk(test)):
                            findings.append((node.lineno, "guarded_nested_parallel", f"outer loop on line {parent.lineno}"))
                        break
                    parent = parents[parent]
    return [{"file":filename, "line":line, "kind":kind, "detail":detail}
            for line,kind,detail in sorted(set(findings))]


def precheck(response, work, *, check_tile_fill=False, check_loop_bounds=False, strict=False):
    from agent.generation_evidence import ref
    from runner.process import save
    rows = [row for file in response["files"] if file["path"].endswith(".py")
            for row in kernel_findings(file["content"], file["path"],
                                       check_tile_fill=check_tile_fill, strict=strict)]
    if check_loop_bounds:
        rows += [row for file in response["files"] if file["path"].endswith(".py")
                 for row in conditional_loop_bound_findings(file["content"],file["path"])]
    receipt = {"normalized":ref(work / "normalized.json"), "findings":rows}
    save(work / "kernel-precheck.json", receipt)
    if rows:
        first = rows[0]
        raise ValueError(f'{first["file"]}:{first["line"]} {first["kind"]}: {first["detail"]}')


def conditional_loop_bound_findings(source, filename):
    tree=ast.parse(source,filename)
    aliases={a.asname for n in tree.body if isinstance(n,ast.Import)
             for a in n.names if a.name=="tilelang.language" and a.asname}
    aliases.update(a.asname or a.name for n in tree.body if isinstance(n,ast.ImportFrom)
                   and n.module=="tilelang" for a in n.names if a.name=="language")
    def api(node,name):
        return isinstance(node,ast.Attribute) and node.attr==name and isinstance(node.value,ast.Name) and node.value.id in aliases
    findings=[]
    for fn in ast.walk(tree):
        if not isinstance(fn,ast.FunctionDef) or not any(api(d,"prim_func") for d in fn.decorator_list):
            continue
        mutable={t.id for n in ast.walk(fn) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
                 and api(n.value.func,"alloc_var") for t in n.targets if isinstance(t,ast.Name)}
        for node in ast.walk(fn):
            for field in ("body","orelse"):
                statements=getattr(node,field,[])
                if not isinstance(statements,list):
                    continue
                for definition,branch,consumer in zip(statements,statements[1:],statements[2:]):
                    if (not isinstance(definition,ast.Assign) or len(definition.targets)!=1
                            or not isinstance(definition.targets[0],ast.Name) or not isinstance(branch,ast.If)
                            or not isinstance(consumer,ast.For) or not isinstance(consumer.iter,ast.Call)
                            or not api(consumer.iter.func,"serial")):
                        continue
                    name=definition.targets[0].id
                    if name in mutable:
                        continue
                    if not any(isinstance(n,ast.Name) and n.id==name for n in ast.walk(branch.test)):
                        continue
                    if not any(isinstance(n,ast.Name) and n.id==name for arg in consumer.iter.args for n in ast.walk(arg)):
                        continue
                    assignments=[n for n in branch.body+branch.orelse if isinstance(n,ast.Assign)
                                 and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)]
                    for changed in assignments:
                        if ast.dump(changed.value)==ast.dump(definition.value):
                            continue
                        findings.append(dict(file=filename,line=changed.lineno,kind="conditional_loop_bound_rebinding",
                            variable=name,declaration_line=definition.lineno,branch_line=branch.lineno,use_line=consumer.lineno,
                            detail="Immutable scalar "+name+" is rebound inside a conditional and then used as a loop bound outside it. "
                                   "In the installed eager frontend, the recorded clamp rebound the stop to K even when its predicate was false, "
                                   "causing repeated suffix accumulation. Express the bound once, keep its consumer in its defining region, "
                                   "or use mutable scalar storage declared before the branch. Preserve K coverage and both FP16 boundaries."))
    return findings
