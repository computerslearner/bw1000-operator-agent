"""Verify a source in one process against both public long-reduction families."""
import ast
import json
import os
from pathlib import Path
from agent import generation_projection as worker
from agent.generation_evidence import checked, read, ref
from runner.contract import ROOT
from runner.process import save

EIGHT = ROOT / "configs/matmul_bias_silu_public_eightway_v1.json"
TAIL = ROOT / "configs/matmul_bias_silu_public_tail_v1.json"


def specification(option, task, public):
    base = worker.protocol(public, task)
    expected = {"eight_sha256": ref(EIGHT)["sha256"]}
    if "tail_sha256" in option:
        expected["tail_sha256"] = ref(TAIL)["sha256"]
    if option != expected:
        raise ValueError("public eight-way input binding changed")
    extra = read(EIGHT)
    if extra["axes"] != base["axes"]:
        raise ValueError("projection axes disagree")
    cases = base["cases"] + extra["cases"]
    if "tail_sha256" in option:
        tail = read(TAIL)
        if tail["axes"] != base["axes"]:
            raise ValueError("public tail axes disagree")
        cases += tail["cases"]
    if len({tuple(row["shape"]) for row in cases}) != len(cases):
        raise ValueError("duplicate public projection shape")
    return {"axes": base["axes"], "cases": cases}


def check(directory, state, candidate, option, public):
    from optimization.device_worker import container, run_container
    from optimization.jobs import device_slot
    from runner.device import assigned_pci_bus_id

    spec = specification(option, state["task"], public)
    cmd, bind = container(directory, memory="6g")
    spec_path = directory / "inputs.json"
    save(spec_path, spec)
    for name in ("agent", "tasks/task_catalog.json", "tasks/" + worker.TASK):
        bind(ROOT / name, ROOT / name)
    host_mode = os.environ.get("HLK_ISOLATION_MODE") == "host"
    if host_mode:
        source_arg = str(candidate.directory / "source" / candidate.manifest["entry"])
        os.environ["HLK_PUBLIC_PROJECTION_PATH"] = str(spec_path)
    else:
        bind(spec_path, "/projection.json")
        bind(candidate.directory / "source", "/candidate")
        source_arg = "/candidate/" + candidate.manifest["entry"]
        os.environ["HLK_PUBLIC_PROJECTION_PATH"] = "/projection.json"
    with device_slot(wait_seconds=900) as slot:
        log = run_container(directory, cmd, ["-m", "agent.generation_projection", "--source",
            source_arg, "--plan", json.dumps(state["plan"])], 600, slot)
    raw = worker.observation(log)
    if raw["pci"] != assigned_pci_bus_id():
        raise ValueError("joint projection used another physical card")
    data = dict(**raw, spec=ref(spec_path), worker=ref(Path(worker.__file__)),
                candidate=candidate.id, manifest=candidate.manifest_sha256, plan=state["plan"],
                passed=worker.verdict(raw["rows"], spec), log=ref(log))
    path = directory / "report.json"
    save(path, data)
    return ref(path), data


def verify(binding, state, candidate, option, public, *, require_pass=True):
    spec = specification(option, state["task"], public)
    data = read(checked(binding))
    raw = worker.observation(checked(data["log"]))
    if (read(checked(data["spec"])) != spec or data["worker"] != ref(Path(worker.__file__))
            or data["candidate"] != candidate.id or data["manifest"] != candidate.manifest_sha256
            or data["plan"] != state["plan"] or data["pci"] != state["validation_pci"]
            or raw != {"pci": data["pci"], "rows": data["rows"]}):
        raise ValueError("joint projection receipt differs from source, inputs or device log")
    passed = worker.verdict(raw["rows"], spec)
    if data["passed"] is not passed or (require_pass and not passed):
        raise ValueError("joint projection verdict mismatch")
    return data


def add_rejected_excerpts(feedback, previous):
    path = previous / "kernel-precheck.json"
    if not path.is_file():
        return
    receipt = read(path)
    if receipt["findings"]:
        if checked(receipt["normalized"]) != previous / "normalized.json":
            raise ValueError("kernel precheck belongs to a different response")
        rejected = read(previous / "normalized.json")
        feedback["rejected_source_findings"] = receipt["findings"]
        feedback["rejected_excerpts"] = [
            {"file":row["file"], "line":row["line"], "source":src["content"].splitlines()[row["line"]-1]}
            for row in receipt["findings"][:8] for src in rejected["files"] if src["path"] == row["file"]]


def host_list_index_feedback(feedback, parent):
    points = feedback.get("visible_counterexample", {}).get("points", [])
    if not any(p.get("check", {}).get("status") == "source_error"
               and "list indices must be integers or slices, not Var" in p["check"].get("error", "") for p in points):
        return
    entry = parent.manifest["entry"]
    source = parent.files[entry].decode()
    tree = ast.parse(source)
    lists = {target.id for node in ast.walk(tree) if isinstance(node, ast.Assign)
             and isinstance(node.value, (ast.List, ast.ListComp)) for target in node.targets
             if isinstance(target, ast.Name)}
    sites = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id in lists and isinstance(node.slice, ast.Name)):
            sites.append({"line":node.lineno, "expression":ast.unparse(node)})
    feedback["host_list_index"] = {
        "candidate":parent.id, "file":entry, "possible_sites":sites[:8],
        "hint":"The public build raised a Python list-index TypeError for a TileLang Var. "
               "Inspect host-list subscripts reached from the PrimFunc. Express dynamic trip counts "
               "with integer IR arithmetic or use a statically specialized host loop. "
               "Keep the grouped K coverage, guard its tail and retain both FP16 roundings."}


def reduction_source_feedback(feedback, parent, *, check_loop_bounds=False):
    points = feedback.get("visible_counterexample", {}).get("points", [])
    failures = [p for p in points if len(p.get("shape", [])) == 3
                and p["shape"][0] <= 16 and p["shape"][2] >= 4096]
    if not failures:
        return
    name = parent.manifest["entry"]
    source = parent.files[name].decode()
    tree = ast.parse(source)
    if check_loop_bounds:
        from agent.generation_kernel_checks import conditional_loop_bound_findings
        bounds=conditional_loop_bound_findings(source,name)
        if bounds:
            feedback["conditional_bound_diagnostic"]={
                "candidate":parent.id,"source_hashes":parent.manifest["files"],"file":name,"findings":bounds,
                "basis":"source binding pattern validated against the recorded PrimFunc IR and public output fingerprints",
                "hint":"The source can compile while iterating the wrong stop. Preserve depth-sized K coverage and repair the bound definition using the installed mutable-scalar or single-expression semantics."}
            return
    parents={child:node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    prims=[fn for fn in ast.walk(tree) if isinstance(fn,ast.FunctionDef)
           and any(isinstance(d,ast.Attribute) and d.attr=="prim_func" for d in fn.decorator_list)]
    sites = []
    for fn in prims:
        for loop in ast.walk(fn):
            if (isinstance(loop, ast.For) and isinstance(loop.iter, ast.Call)
                    and isinstance(loop.iter.func, ast.Attribute) and loop.iter.func.attr == "serial"
                    and len(loop.iter.args) == 1 and isinstance(loop.iter.args[0], ast.Name)
                    and loop.iter.args[0].id == "K"):
                if check_loop_bounds:
                    if len(prims)!=1:
                        continue
                    owner=parents.get(loop)
                    alternative_route=False
                    while owner is not None and owner is not fn:
                        if isinstance(owner,ast.If) and owner.orelse:
                            alternative_route=True
                            break
                        owner=parents.get(owner)
                    if alternative_route:
                        continue
                sites.append({"function":fn.name, "line":loop.lineno,
                              "source":source.splitlines()[loop.lineno-1].strip()})
    numeric = [p["shape"] for p in failures if p["check"]["status"] == "numeric_fail"]
    errors = [p for p in failures if p["check"]["status"] == "source_error"
              and "has been used before definition" in p["check"].get("error", "")]
    if numeric and sites:
        feedback["long_k_source_diagnostic"] = {
            "candidate":parent.id, "source_hashes":parent.manifest["files"],
            "file":name, "failed_public_shapes":numeric, "forward_K_sites":sites,
            "basis":"public full-tensor numerical failures and static source locations",
            "hint":"Inspect the route selected by each failing long-K shape. A single forward FP32 "
                   "sum and blocked updates to that same sum preserve the rejected order. The public "
                   "order witness reproduced the reference rounding with separate cyclic group sums "
                   "followed by ordered combination. Keep the working short-K path, cover every K "
                   "exactly once and retain both FP16 boundaries. These sites are diagnostic, not a "
                   "proof about other algorithms or unobserved candidate intermediates."}
    if errors:
        feedback["tail_layout_diagnostic"] = {
            "candidate":parent.id, "source_hashes":parent.manifest["files"], "file":name,
            "failed_public_shapes":[p["shape"] for p in errors],
            "hint":"On the recorded masked column tile, HCU layout inference made the accumulator "
                   "owner depend on the serial reduction index; SplitHostDevice then found that "
                   "index outside its defining loop. Renaming the index and inlining the mask did "
                   "not fix the recorded source. Inspect the fragment loads and serial-K Parallel "
                   "updates. Use a fixed output owner with private group partials, preserving the "
                   "group order, short-K route, tail masks and two FP16 roundings."}


def repair_context(feedback, state, parent, config, previous):
    from agent.generation_diagnostics import add_geometry_observation
    from runner.device import assigned_pci_bus_id

    add_rejected_excerpts(feedback, previous)
    option = config.get("model", {}).get("generation_first_draft", {})
    if isinstance(option, dict) and option.get("order_witness"):
        feedback["order_witness"] = order_witness(option["order_witness"])
    if parent is None:
        return
    option = config["joint_projection"]
    model = config["model"]
    current = dict(state, validation_pci=assigned_pci_bus_id())
    frozen = config.get("joint_parent")
    if frozen and parent.id == frozen["candidate"]:
        public = verify(frozen["report"], current, parent, option, model["generation_public_projection"], require_pass=False)
        feedback["visible_counterexample"] = worker.feedback(public, "observed_orders")
    host_list_index_feedback(feedback, parent)
    reduction_source_feedback(feedback, parent,check_loop_bounds=model.get("generation_loop_bound_check",False))
    add_geometry_observation(feedback, current, {**model, "geometry_sha256":config["geometry_sha256"]})
    feedback["edit_scope"] = (
        "Keep the working per-output mapping and the two final FP16 casts. "
        "For a long reduction consider processing groups in series: only the current FP32 group sum "
        "and its running FP32 total must be live. Reuse your existing parallel index consistently. "
        "Tiles belonging to one group are interleaved across K. Outside the measured long-K family "
        "preserve your working short reduction. Use a general shape rule rather than coordinate fixes. "
        "A deleted scratch name must not remain at use sites. Keep any Parallel loops separated by "
        "an output bounds check from nesting. All required initialization and combination steps must be in your edits.")
    if config.get("projection_calibration"):
        evidence = calibration_context(config["projection_calibration"])
        feedback["measured_dispatch"] = evidence
        if "repair_observation" in feedback:
            feedback["repair_observation"]["measured_dispatch"] = evidence
            if "order_witness" in feedback:
                feedback["repair_observation"]["order_witness"] = feedback["order_witness"]
        feedback["edit_scope"] += (" On skinny long-K use the calibrated width regimes in measured_dispatch to "
                                   "choose the group count before the kernel. Preserve shorter-K semantics.")
    if feedback.get("rejected_source_findings"):
        from agent.generation_diagnostics import locations
        feedback["prior_files"] = {name:source.decode() for name,source in parent.files.items()}
        feedback["parent_source_hashes"] = dict(parent.manifest["files"])
        feedback["source_locations"] = locations(feedback["prior_files"])
        feedback["edit_parent_note"] = "Apply the replacement to the supplied parent. The rejected draft's locations are diagnostic."


def calibration_context(binding):
    path = ROOT / "configs/matmul_bias_silu_measured_width_dispatch_v1.json"
    if binding != ref(path):
        raise ValueError("projection calibration was not bound to the approved observations")
    facts = read(path)
    return {key:facts[key] for key in ("pci","sampled_MK","ordered_observed_ranges","scope")}


def order_witness(binding):
    path = ROOT / "configs/matmul_bias_silu_public_order_witness_v1.json"
    if binding != ref(path):
        raise ValueError("public order witness binding changed")
    data = read(path)
    return {"pci":data["pci"], "rows":data["rows"], "interpretation": (
        "On one public coordinate per shape, ascending serial FP32 accumulation reproduced the "
        "rejected output. A separate FP32 sum for each cyclic group followed by an ascending "
        "merge reproduced the formal FP16 output. Blocking a single accumulator leaves its order "
        "unchanged. Index every product exactly once across group, cycle and tile offset. "
        "Use a single output-owner mapping for the short and long paths. Keep each value consumed "
        "inside its defining IR region or assign through mutable storage in the outer scope. "
        "These observations only cover the published coordinates.")}


def first_draft_context(payload, strategy):
    if payload["task"]["task_key"] != worker.TASK:
        raise ValueError("projection first draft used for another task")
    path = ROOT / "configs/matmul_bias_silu_geometry_feedback_v1.json"
    if strategy["geometry_sha256"] != ref(path)["sha256"] or strategy["eight_sha256"] != ref(EIGHT)["sha256"]:
        raise ValueError("first-draft public geometry binding changed")
    if "previous_result" in payload and not strategy.get("calibration"):
        return payload
    facts = read(path)
    extra = read(EIGHT)
    public = dict(payload["public_projection"])
    public["shapes"] = [*public["shapes"], *(r["shape"] for r in extra["cases"])]
    public["geometry"] = {"observed_pci":facts["device"], "width_to_groups_depth":facts["width_anchors"],
                          "sampled_MNK":facts["scope_MNK"], "width_neighbour_hits":facts["width_check"]}
    if strategy.get("mapping") in ("scalar_output_owner_v3","scalar_output_owner_v4"):
        public["interface_observations"] = {
            "grid_binding":"T.Kernel returns only its positional grid coordinates. One grid dimension gives one Var; threads does not add another returned coordinate.",
            "thread_binding":"Inside T.Kernel obtain the x-lane with T.get_thread_binding(). T.threadIdx is absent from this installed API.",
            "private_state":"T.alloc_var(dtype, init) is mutable scalar state in this DSL. Assign and read it by name throughout every branch; indexing that scalar as a buffer is invalid.",
            "lexical_regions":"A plain scalar first defined in a tensor-dependent if/else arm cannot be consumed after that arm. Allocate mutable state before the conditional, or keep its consumer in the same region.",
            "source":"Installed language/kernel.py KernelLaunchFrame.__enter__, get_thread_binding, and language/allocate.py alloc_var; replayed compiler diagnostics."}
    if strategy.get("mapping") == "scalar_output_owner_v4":
        public["interface_observations"]["conditional_loop_bound"] = (
            "In the recorded eager PrimFunc factory, a plain bound set to start+depth, then rebound "
            "inside if bound>K, was consumed as K outside the if. The IR loop traversed start..K on "
            "every tile. Four actual wrong outputs matched the resulting repeated-suffix weights. "
            "Treat plain scalar bindings as immutable across IR regions. Define a loop bound with "
            "one expression or use mutable scalar storage declared before the conditional. Keep "
            "the intended depth-sized coverage and guard the last partial tile.")
    if strategy.get("public_tail"):
        if strategy["public_tail"] != ref(TAIL):
            raise ValueError("first-draft public tail binding changed")
        public["shapes"] += [r["shape"] for r in read(TAIL)["cases"]]
    if strategy.get("calibration"):
        public["measured_dispatch"] = calibration_context(strategy["calibration"])
        if strategy.get("order_witness"):
            public["order_witness"] = order_witness(strategy["order_witness"])
        if "previous_result" in payload:
            return {**payload, "public_projection":public}
        guidance = (
            "Implement both the shorter-K serial route and the measured skinny long-K route in this first module. "
            "For similarly skinny long-K projections infer width boundaries from the device calibration ranges. "
            "Select the group count and depth at host build time. One hardware lane with a bounds guard can own "
            "one output and use scalar FP32 storage. In the grouped route accumulate contiguous depth-sized tiles "
            "cyclically assigned to each group, then combine in ascending group order. Each group must start at zero. "
            "Keep ordinary forward FP32 on shorter K. Round to FP16 after GEMM and again after bias, then SiLU. "
            "Write your own mapping and loops. Use only the registered build ABI and generic TileLang primitives.")
        mapping = strategy.get("mapping")
        if mapping in ("scalar_output_owner_v1", "scalar_output_owner_v2", "scalar_output_owner_v3", "scalar_output_owner_v4"):
            guidance += (" For this correctness trial, use one guarded hardware lane per output for both "
                         "branches. In the short path, use direct A/B loads and one scalar FP32 sum. "
                         "In the long path, reuse one scalar group partial and one running total. "
                         "Keep K loops serial. Omit matrix tiles, shared copies, multidimensional "
                         "Parallel loops and matrix intrinsics for this first implementation.")
        elif mapping is not None:
            raise ValueError("unsupported projection mapping guidance")
        if mapping in ("scalar_output_owner_v2", "scalar_output_owner_v3", "scalar_output_owner_v4"):
            guidance += (" The long-K grouped route is a numerical requirement of these measured cases. "
                         "A single forward K loop for every shape has already failed all three published "
                         "long-K full outputs even with both FP16 casts. Emit both routes now. In the "
                         "grouped route reset a current group sum, visit its cyclic tiles, finish that "
                         "group and add it once to the total. A blocked single accumulator does not "
                         "implement this order. Validate index coverage and the final partial tile. "
                         "The observed HCU layout inference gave a fragment accumulator an owner "
                         "depending on serial k for a masked 32-column tile and then used k outside "
                         "its scope. Direct guarded lanes with scalar private state avoid that "
                         "observed layout dependency. Before ending the module, check that the long "
                         "route, its host selection and both roundings are actually present.")
            public["implementation_requirements"] = {
                "short_K":"forward FP32 accumulation",
                "measured_skinny_long_K":"cyclic depth-sized tiles per group, merge completed groups in order",
                "rounding":["FP16 after completed product", "FP16 after adding bias"],
                "output_ownership":"one guarded hardware lane per output",
                "tail":"guard every product and output, preserve cyclic group assignment"}
        return {**payload, "public_projection":public, "first_draft_guidance":guidance}
    return {**payload, "public_projection":public, "first_draft_guidance": (
        "Implement a compact correctness-first kernel with one owner per output. " 
        "Short K development supports ascending serial FP32 products. On measured skinny long K, "
        "the pair [G,D] denotes cyclic assignment of consecutive D-product tiles to G FP32 sums. "
        "You can visit one group at a time with a running total and one current group sum per output. "
        "Handle final partial tiles; round only after combining, then again after bias. "
        "Use the width observations as a general rule in the sampled family. The nearest width "
        "is approximate. A single multidimensional Parallel or explicit lane with private local "
        "state avoids interrupted nesting of parallel loops. Preserve the output ABI.")}
