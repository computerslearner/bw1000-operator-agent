"""Expose only visible counterexamples and source locations from this model lineage."""
import ast,hashlib
import math
import struct

def locations(files):
 result=[]
 for name,source in files.items():
  try:tree=ast.parse(source)
  except SyntaxError:continue
  lines=source.splitlines()
  for n in ast.walk(tree):
   if isinstance(n,(ast.For,ast.Assign,ast.AnnAssign,ast.Subscript)):
    result.append({'file':name,'line':n.lineno,'kind':type(n).__name__,'text':lines[n.lineno-1][:280]})
 return sorted({(r['file'],r['line']):r for r in result}.values(),key=lambda r:(r['file'],r['line']))[:28]

def adjacent_product_rounding(stages):
    """Report a rounding boundary only when the two reference products round across it."""
    p = stages.get("P_fp32")
    dot = stages.get("independent_fp64_dot")
    c = stages.get("C_fp16")
    if not all(type(v) in (float, int) and math.isfinite(v) for v in (p, dot, c)):
        return None
    try:
        raw = [struct.pack(">e", v) for v in (p, dot)]
    except OverflowError:
        return None
    rounded = [struct.unpack(">e", v)[0] for v in raw]
    if rounded[0] != c or rounded[0] == rounded[1]:
        return None

    def rank(bits):
        value = int.from_bytes(bits, "big")
        return -(value & 0x7fff) if value & 0x8000 else value

    if abs(rank(raw[0]) - rank(raw[1])) != 1:
        return None
    midpoint = sum(rounded) / 2
    return {
        "formal_fp32_product": p, "formal_fp16_product": c,
        "independent_fp64_dot": dot, "independent_rounded_fp16": rounded[1],
        "adjacent_fp16": sorted(rounded), "midpoint": midpoint,
        "formal_minus_midpoint": p - midpoint, "independent_minus_midpoint": dot - midpoint,
        "exact_midpoint_tie": midpoint in (p, dot),
    }


def product_sites(files):
    sites = []
    for name, source in sorted(files.items()):
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        from agent.generation_source_diagnostics import bound_names
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a for a in node.names if a.name == "tilelang.language" and a.asname)
            elif isinstance(node, ast.ImportFrom) and node.module == "tilelang" and not node.level:
                imports.update(a for a in node.names if a.name == "language")
        aliases = {a.asname or a.name for a in imports}
        for node in ast.walk(tree):
            if node not in imports:
                aliases.difference_update(bound_names(node))
        seen = set()
        lines = source.splitlines()
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                continue
            receiver = call.func.value
            if not isinstance(receiver, ast.Name) or receiver.id not in aliases:
                continue
            op = call.func.attr
            if op in ("Cast", "cast"):
                if not call.args or not isinstance(call.args[0], ast.Constant) or call.args[0].value != "float16":
                    continue
            elif op != "gemm":
                continue
            key = (call.lineno, op)
            if key not in seen:
                sites.append({"file":name, "line":call.lineno, "op":op, "text":lines[call.lineno-1].strip()[:280]})
                seen.add(key)
    return sorted(sites, key=lambda site: (site["op"] != "gemm", site["file"], site["line"]))[:16]


def product_feedback(feedback):
    rows = []
    for case in feedback.get("failures", ()):
        point = case.get("first_violation") or {}
        stages = point.get("reference_stages") or {}
        if case.get("status") != "numeric_fail" or not point.get("position") or stages.get("position") != point["position"]:
            continue
        evidence = adjacent_product_rounding(stages)
        if evidence:
            rows.append({"case_id":case.get("case_id"), "position":point["position"], **evidence})
    if rows:
        feedback["product_rounding_diagnostic"] = {
            "visible_points":rows, "parent_source_sites":product_sites(feedback.get("prior_files", {})),
            "hypothesis":("At these public coordinates the formal full FP32 GEMM and the independent dot "
                          "round to adjacent FP16 products. Candidate intermediates are unknown. Test whether "
                          "a different FP32 accumulation order can account for the final mismatch. Preserve "
                          "the contract casts and final activation. Use target-supported operations and "
                          "preserve accumulator scope across K. The formal GEMM remains the reference. "
                          "Do not add per-coordinate fixes, epsilons or a reference/library fallback."),
        }


def previous_public_observation(feedback, state, previous):
    """Keep the measured public failure when an unapplied point edit produced no new source."""
    from agent.generation_evidence import checked, read
    from runner.observation import digest

    attempts = state.get('attempts') or []
    if (not attempts or attempts[-1].get('kind') != 'point_patch' or state.get('candidate')
            or state.get('stage') != 'generate' or not state.get('parent_candidate')):
        return None
    snapshot = previous / 'parent_state.json'
    if not snapshot.is_file():
        return None
    parent = read(snapshot)
    owner = state.get('id')
    shared = state.get('shared_checkpoint')
    if shared and parent.get('id') != owner:
        prior = read(checked(shared['state']))
        if (checked(shared['edit_parent']) != snapshot or prior.get('attempts') != attempts
                or prior.get('parent_candidate') != state['parent_candidate']
                or shared['run_id'] != prior.get('id')):
            raise ValueError('shared repair checkpoint differs from the observed parent')
        owner = shared['run_id']
    if (parent.get('id') != owner or parent.get('task') != state.get('task')
            or parent.get('candidate') != state['parent_candidate'] or not parent.get('independent_validation')):
        return None
    proof = read(checked(parent['independent_validation']))
    visible = proof.get('visible_failure')
    if (not visible or proof.get('candidate') != parent['candidate']
            or proof.get('source_hashes') != feedback['parent_source_hashes']):
        return None
    request = previous / 'request.json'
    if digest(request) != attempts[-1]['request_sha256']:
        raise ValueError('previous repair request changed')
    import json
    sent = json.loads(read(request)['messages'][-1]['content'])['previous_result']
    if sent.get('visible_counterexample') == visible:
        return visible
    return None


def augment(feedback,state,previous):
 if state.get("task") in ("matmul_v1","matmul_bias_silu_v1") and state.get("status") == "numeric_fail":
  product_feedback(feedback)
  if state.get("evaluation") and feedback.get("failures"):
   from agent.generation_product_probe import public_order_probes
   probes = public_order_probes(state, feedback["failures"])
   if probes:
    feedback["public_accumulation_probes"] = {
        "points":probes,
        "interpretation":("CPU FP32 simulations on the published failure coordinates. forward_k maintains "
                          "one running sum through K; groups_of_16_then_forward resets a local sum every "
                          "16 products and adds the partials. Compare both values against the measured formal "
                          "product. Agreement is local to a coordinate. Neither probe observes a candidate "
                          "intermediate or establishes the backend order on other inputs."),
    }
 feedback['source_locations']=locations(feedback.get('prior_files',{}))
 feedback['parent_source_hashes']={k:hashlib.sha256(v.encode()).hexdigest() for k,v in feedback.get('prior_files',{}).items()}
 feedback['counterexample_scope']='Only visible development examples below; evaluator-only extra input details and labels are excluded.'
 visible = None
 if state.get('independent_validation'):
  from agent.generation_evidence import checked,read
  receipt=read(checked(state['independent_validation']))
  if receipt['candidate']!=state.get('candidate'):raise ValueError('counterexample feedback candidate mismatch')
  visible = receipt.get('visible_failure')
 else:
  visible = previous_public_observation(feedback, state, previous)
 if visible:
  feedback['visible_counterexample'] = visible
  kind = visible.get('kind')
  if kind=="public_projection":
   explanation="On these public long-K inputs compare the returned final values to the same-shape full FP32 reference. Only the reference intermediate stages are observed. Preserve accuracy on shorter shapes."
  elif kind=='public_residual_rounding':
   explanation='Public development probes exercise the two uses of the residual sum separately. Compare the final outputs with the reference and inspect the corresponding arithmetic in your own source. Candidate intermediates are unobserved.'
  elif kind=='visible_precision_boundary':
   explanation='Observed legal input violates the original numerical contract; inspect your own source locations and arithmetic against the unchanged reference. Candidate intermediate values remain unknown. No corrected kernel is supplied.'
  else:
   explanation='For a legal one-hot input, the contract output is one. Observed values reveal a missed/repeated coefficient. Inspect your loop bounds and subscript expressions at source_locations; no corrected algorithm is supplied.'
  feedback['counterexample_interpretation']=explanation
 feedback['instruction']='Return a complete corrected original source or the explicitly requested parent-bound local edits. Preserve dtype boundaries, all shapes, output ownership and original tolerance; speed is irrelevant.'
 return feedback


def add_geometry_observation(feedback, state, config):
    """Attach public shape evidence only to a matching, visible repair failure."""
    from agent.generation_evidence import read, ref
    from runner.contract import ROOT

    if state["task"] != "matmul_bias_silu_v1":
        return
    visible = feedback.get("visible_counterexample") or {}
    points = visible.get("points", []) if visible.get("kind") == "public_projection" else []
    checks = [point.get("check", {}) for point in points]
    public_failure = any(check.get("status") == "numeric_fail" for check in checks)
    diagnostics = "\n".join([*feedback.get("compiler_diagnostics", []),
                             *(check.get("error", "") for check in checks if check.get("status") == "source_error")])
    layout_failure = "StructuralEqual" in diagnostics and "indices" in diagnostics
    if not public_failure and not layout_failure:
        return
    spec_path = ROOT / "configs/matmul_bias_silu_geometry_feedback_v1.json"
    if config.get("geometry_sha256") != ref(spec_path)["sha256"]:
        raise ValueError("public geometry feedback binding changed")
    spec = read(spec_path)
    from runner.device import assigned_pci_bus_id

    active_pci = assigned_pci_bus_id()
    if active_pci != spec["device"] or state.get("validation_pci", active_pci) != active_pci:
        return
    evidence = {"layout_observation": spec["layout"]}
    if public_failure:
        evidence.update(width_to_groups_depth=spec["width_anchors"], sampled_MNK=spec["scope_MNK"],
                        reduction=spec["reduction"], width_neighbour_hits=spec["width_check"],
                        scope="These are public measurements. Nearest log-width missed a boundary; use the anchors as a local hypothesis. Keep other shapes correct.")
    feedback["repair_observation"] = evidence
