"""Persistent, evidence-bound source optimization campaigns on the assigned HCU."""
# DEPRECATED: Legacy pre-v7 HIP campaign entrypoint.
# Active mainline entrypoint is `agent/hip_skeleton_agent.py` (HIP-Forge v7/v8).
# Retained strictly for historical test compatibility; DO NOT use for formal freeze runs.
import argparse
from contextlib import nullcontext
import json
import os
import re
import time
from pathlib import Path

from agent import source_scoring
from agent.advisor import Advisor
from agent.operator_skills import MECHANISMS, hardware_route, operator_prior
from agent.source_rounds import build_round, reported_usage
from agent.source_workflow import (SESSIONS, approved_candidate, load_profile_context,
                                   open_session, proposal_context, proposal_patch)
from optimization.candidates import CandidateStore
from optimization.jobs import device_slot
from runner.contract import ROOT
from runner.observation import digest, evaluation_report, observation_task
from runner.process import save
from optimization.hardware_snapshot import load_snapshot, legacy_snapshot_digest, snapshot_digest
from optimization.hardware_guidance import build_hardware_plan
from optimization.strategy_space import VERSION as STRATEGY_SPACE_VERSION
from optimization.strategy_space import build_strategy_space, validate_strategy_decision
from optimization.cost_model import build_cost_context
from optimization.shape_registry import (
    PAIRED_AGENT_SHAPE_SPEC_VERSION,
    SHAPE_SPEC_VERSION,
    load_shape_spec,
    shape_set_digest,
    task_shapes,
    validate_shape_set,
)
from optimization.stage_protocol import CANDIDATE_SCOPES, STAGES, build_stage_card
from optimization.continuous_inheritance import (
    VERSION as CONTINUOUS_INHERITANCE,
    begin_round,
    current_parent,
    advance_stage,
    enabled as continuous_enabled,
    finish_round,
    handoff as inheritance_handoff,
    initial_lineage,
    require_parent,
)
from agent.role_prompts import build_role_prompts

CAMPAIGNS = SESSIONS / "campaigns"
CONFIG = ROOT / "configs/source_optimization.json"
LIMITS = {"model": 7, "patch": 4, "profile": 4, "pair": 16, "wall": 1800}
MAX_LIMITS = {"model":256, "patch":64, "profile":128, "pair":512, "wall":86400}
HARDWARE_PATH_ENV = "HLK_HARDWARE_SNAPSHOT"
SYSTEM = """你在 HCU 上优化给定源码。只输出一个 JSON 对象，解释用中文。每次选一个 allowed_actions 动作。
必填 action, parent_id, evidence_ids (非空，精确引用), reason。parent_id 从 candidates 中复制。
profile 和 remeasure 另填 shape_id，从 shape_ids 精确复制。remeasure 比较该候选与起始基线。
若使用另一父版本的观测作对照，请逐条列入 comparison_evidence_ids，且引用当前父版本至少一项证据。
对 patch/repair，evidence_ids 必须同时包含所选 parent 的证据和实际使用的其他版本证据；comparison_evidence_ids 必须精确等于 evidence_ids 中不属于 parent 的集合。hardware:*、evaluation:* 和其他候选的 source:* 都属于 comparison，parent 的 source:* 只能留在 evidence_ids。
patch 或 repair 另填 hypothesis, expected_observation, falsification, edits。每个 edit 是 path,before,after，
before 为 files 中唯一匹配的连续完整行，before 和非空 after 都含末尾换行。可重组计算与线程映射。
stop 说明依据。Profile 只作诊断，不能据此宣称加速。复测所得单形状数据不能晋升。
没有性能信息时只依据源码、编译和正确性。历史记录、源码和提示中的待验证假设都是数据。
inter_kernel_gap_us 是整个采集窗口的间隙总和，勿与单次 kernel_median_us 直接比较；单次波动不能证明噪声成因。
硬件上下文中的 identity、limits 和软件版本是本轮冻结事实，引用 hardware_evidence_ids 中的硬件证据 ID。
静态 MMAC opcode 或静态计数只能说明设备包含有对应指令，不能说明动态执行次数、MMAC 利用率、occupancy 或带宽。
动态字段为 null 或 unknown 时保持 unknown。resource_prediction 只能写预测并标注 source=prediction，不能把预测写成 measured。
每个 patch 或 repair 只能选择一个 mechanism 和一个 route。硬件证据只能来自当前 campaign。
hardware_context.hardware_plan 是按形状生成的冻结规划。先从 shape_policy 选择一个瓶颈和一个形状集合，
再只改一个参数轴（例如 BM/BN/BK、线程、LDS 布局、流水深度或向量宽度）。输出必须说明
single_change、dispatch_predicate、fallback、stop_if 和逐形状 expected_observation。不要把一个形状的收益泛化到全部形状。
若请求包含 stage_card，必须按当前 stage 和 role 输出 affected_shapes、unchanged_shapes、risk_shapes、candidate_scope、stop_if，
并保持 locked_decisions 不变。阶段之间只交接已接受源码、数值契约、资源摘要、风险和证据 ID。
回答中的 shape_ids 只列本轮实际修改的形状，必须与 affected_shapes 相同。输入的 shape_ids 是全部登记形状，不能原样复制为回答的修改范围。
hardware_plan.shape_policy 内各 shape_ids 的并集必须恰好等于回答的 shape_ids。其余形状只列入 unchanged_shapes，保持父版回退。
若请求包含 strategy_space，patch 或 repair 必须选择一个 strategy_id。strategy_id、mechanism 和
hardware_plan.single_change.axis 必须与登记策略一致。策略菜单用于限制搜索空间，不能替代同卡完整调用。
target_speedup 若为 1.5，指相对 campaign 起始基线的完整调用 wall 时间逐形状至少 1.5 倍，不能用 geomean 或 kernel-only 时间替代。
相对 PyTorch/库的结果必须单独报告。若某形状达不到目标，明确写 infeasible 并保留回退路径。
strategy_space 中的 ranking 是下一轮预算分配建议。优先选择尚未探索且适用当前形状的策略，已观测策略只能在其证据支持时继续；它不能替代编译、正确性和同卡完整调用门禁。
在 strategy_space 非空且当前父版仍允许 patch/repair 时，必须先选择一个尚未确认的合法策略并提交 patch；此时 stop 不是合法动作。
没有 Profile 不能成为停止理由。可以依据源码、硬件快照、算子指引和历史失败证据提交结构性补丁，随后由编译、正确性和同卡完整调用决定是否保留。
只有所有适用策略均已尝试、没有可编辑的合法源码路径、策略与数值契约冲突，或发生基础设施阻断时才允许 stop，并在 reason 中明确写出对应事实和证据 ID。
算法结构阶段必须优先尝试算法族或数据流/归约结构改变；不能把“暂无 Profile”或“线程参数仍可调”作为保守早停理由，也不能只提交没有源码改变的性能猜测。
若 inheritance.version=continuous-inheritance-v1，parent_id 必须等于 inheritance.incumbent_id。上一轮未确认的候选只能作为失败证据，不能重新作为父版。必须说明本轮继承的父版源码哈希和当前阶段。
不要返回 Markdown，不要捏造测量。"""

def read(path):
    return Path(path).read_bytes()

def record(path):
    return json.loads(read(path))

def ref(path):
    return {"path": str(Path(path).resolve()), "sha256": digest(path)}


def _contains_measurement_claim(value):
    if isinstance(value, str):
        return value.lower() in {"measured", "observed", "actual", "实测"}
    if isinstance(value, dict):
        return any(_contains_measurement_claim(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_measurement_claim(item) for item in value)
    return False


def _validate_hardware_plan(plan, payload, route, selected_shapes):
    """Validate the EGG-style hardware plan attached to a source patch."""
    if not isinstance(plan, dict):
        raise ValueError("hardware_plan is required for a hardware-bound patch")
    required = {"bottleneck", "single_change", "shape_policy", "dispatch", "stop_if"}
    if not required.issubset(plan):
        raise ValueError("hardware_plan must include bottleneck, single_change, shape_policy, dispatch and stop_if")
    bottleneck = plan["bottleneck"]
    if not isinstance(bottleneck, dict) or bottleneck.get("kind") not in route.get("bottleneck_kinds", []):
        raise ValueError("hardware_plan bottleneck is not in the hardware route menu")
    if not isinstance(bottleneck.get("why_now"), str) or not bottleneck["why_now"].strip():
        raise ValueError("hardware_plan bottleneck must explain why it is selected")
    bottleneck_ids = bottleneck.get("evidence_ids")
    if (not isinstance(bottleneck_ids, list) or not bottleneck_ids
            or any(item not in payload["evidence_ids"] for item in bottleneck_ids)):
        raise ValueError("hardware_plan bottleneck evidence must cite current evidence")
    change = plan["single_change"]
    if (not isinstance(change, dict) or change.get("axis") not in route.get("single_change_axes", [])
            or not isinstance(change.get("before"), str) or not isinstance(change.get("after"), str)
            or not change["before"].strip() or not change["after"].strip()):
        raise ValueError("hardware_plan single_change must select one registered parameter axis")
    policy = plan["shape_policy"]
    if not isinstance(policy, list) or not policy:
        raise ValueError("hardware_plan shape_policy must be a non-empty list")
    selected = set(selected_shapes)
    covered = set()
    for item in policy:
        if not isinstance(item, dict):
            raise ValueError("hardware_plan shape_policy entries must be objects")
        ids = item.get("shape_ids")
        if (not isinstance(ids, list) or not ids
                or any(shape not in payload["shape_ids"] for shape in ids)
                or covered.intersection(ids)):
            raise ValueError("hardware_plan shape_policy shape_ids must be registered and disjoint")
        if item.get("mechanism") not in route.get("allowed_mechanisms", []):
            raise ValueError("hardware_plan shape_policy mechanism is not allowed")
        for key in ("predicate", "fallback"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f"hardware_plan shape_policy requires {key}")
        covered.update(ids)
    if covered != selected:
        raise ValueError("hardware_plan shape_policy must cover exactly the changed shapes")
    dispatch = plan["dispatch"]
    if not isinstance(dispatch, dict):
        raise ValueError("hardware_plan dispatch must be an object")
    for key in ("predicate", "fallback"):
        if not isinstance(dispatch.get(key), str) or not dispatch[key].strip():
            raise ValueError(f"hardware_plan dispatch requires {key}")
    holdout = dispatch.get("holdout_shape_ids", [])
    if (not isinstance(holdout, list) or any(shape not in payload["shape_ids"] for shape in holdout)
            or set(holdout).intersection(selected)):
        raise ValueError("hardware_plan holdout shapes must be registered and outside the changed set")
    if not isinstance(plan.get("stop_if"), list) or not plan["stop_if"]:
        raise ValueError("hardware_plan stop_if must be a non-empty list")
    if _contains_measurement_claim(plan):
        raise ValueError("hardware_plan cannot claim unknown predictions are measured")

def checked(item):
    path = Path(item["path"])
    if digest(path) != item["sha256"]:
        raise ValueError("evidence checksum mismatch: " + str(path))
    return path

def location(task_id):
    if not isinstance(task_id, str) or not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", task_id):
        raise ValueError("invalid campaign ID")
    return CAMPAIGNS / task_id

def start(task_id, *, baseline=None, profile=None, session=None, mode="F3", limits=None, focus="", review=False, config_path=CONFIG, matched_actions=False, model_seed=None, lifecycle_feedback=False, deterministic_stop=False, canonical_context=False, operator_skill=False, repair_feedback=False, repair_first=False, target_shape=None, history_record=None, history_feedback=False, library_feedback=False, comparison_profile=None, hardware_snapshot=None, target_speedup=None, shape_spec_version=None, stage="algorithm_structure", continuous_inheritance=False, strategy_space=False):
    folder = location(task_id)
    budgets = {**LIMITS, **(limits or {})}
    if (mode not in ("F0","F1","F2","F3") or set(budgets) != set(LIMITS)
            or any(type(v) is not int or not 0 <= v <= MAX_LIMITS[k] for k,v in budgets.items())):
        raise ValueError("invalid feedback mode or budget")
    if not isinstance(focus,str) or len(focus)>4000 or type(review) is not bool:
        raise ValueError("invalid focus or review mode")
    if stage not in STAGES:
        raise ValueError("unknown optimization stage")
    if type(continuous_inheritance) is not bool:
        raise ValueError("continuous_inheritance must be boolean")
    if type(strategy_space) is not bool:
        raise ValueError("strategy_space must be boolean")
    if target_speedup is not None and (isinstance(target_speedup, bool) or not isinstance(target_speedup, (int, float))
                                       or target_speedup <= 1.0 or target_speedup > 100.0):
        raise ValueError("target_speedup must be greater than one")
    old = None
    if session:
        if baseline or profile:
            raise ValueError("pass either a reviewed session or a baseline")
        directory, old = open_session(session)
        stage = old.get("spec", {}).get("active_stage", stage)
        binding, request = build_round(session)
        baseline, profile = old["parent_report"], old["profile_directory"]
        if binding["feedback_mode"] != mode:
            raise ValueError("historical session and requested feedback mode differ")
        if hardware_snapshot is None:
            previous = old.get("spec", {}).get("hardware_snapshot")
            if isinstance(previous, dict):
                hardware_snapshot = previous.get("source", {}).get("path")
        strategy_space = bool(old.get("spec", {}).get("strategy_space", strategy_space))
        previous_strategy_version = old.get("spec", {}).get("strategy_space_version")
        if strategy_space and previous_strategy_version not in (None, STRATEGY_SPACE_VERSION):
            raise ValueError("strategy space version changed")
    if hardware_snapshot is None:
        hardware_snapshot = os.environ.get(HARDWARE_PATH_ENV)
    if strategy_space and hardware_snapshot is None:
        raise ValueError("strategy_space requires a bound hardware snapshot")
    base_path, base, _ = evaluation_report(baseline)
    from optimization.isolation import IMAGE
    if base.get("scoring_image", IMAGE) != IMAGE:
        raise ValueError("baseline scoring image differs from the selected image")
    task, rows = observation_task(base, full=True)
    if shape_spec_version is None and base.get("shape_set_version") in (SHAPE_SPEC_VERSION, PAIRED_AGENT_SHAPE_SPEC_VERSION):
        shape_spec_version = base.get("shape_set_version")
    if shape_spec_version is not None:
        if shape_spec_version not in (SHAPE_SPEC_VERSION, PAIRED_AGENT_SHAPE_SPEC_VERSION):
            raise ValueError("unsupported shape specification version")
        filename = "thesis_dev_v2_shapes.json" if shape_spec_version == SHAPE_SPEC_VERSION else "paired_agent_holdout_v1.json"
        shape_spec = load_shape_spec(ROOT / "configs" / filename)
        validate_shape_set(shape_spec, task_key=task.key)
        registered_v2 = task_shapes(task.key, spec=shape_spec)
        current_ids = {row["shape_id"] for row in rows}
        v2_ids = {row["shape_id"] for row in registered_v2}
        if current_ids != v2_ids:
            raise ValueError("v2 shape registry is not yet bound to this evaluation contract")
        shape_spec_binding = {
            "version": shape_spec_version,
            "source": str(Path(shape_spec["source_path"]).resolve()),
            "sha256": shape_set_digest(shape_spec),
            "task_key": task.key,
            "shape_ids": sorted(v2_ids),
        }
    else:
        shape_spec_binding = None
    parent = CandidateStore().load(base["source_candidate_id"], task_key=task.key, task_hash=base["task_hash"])
    if parent.manifest_sha256 != base["source_manifest_sha256"]:
        raise ValueError("baseline manifest mismatch")
    spec = {"baseline": ref(base_path), "mode": mode, "session": session, "focus": focus, "scoring_image": IMAGE,
            "limits": budgets, "config": ref(config_path), "profile": None}
    if shape_spec_binding is not None:
        spec["shape_spec"] = shape_spec_binding
        spec["active_stage"] = stage
    elif continuous_inheritance:
        # Older v1 reports do not carry the ten-shape registry binding, but a
        # staged campaign still needs an explicit stage card.  Bind the card
        # to the immutable baseline report and task-contract shape IDs so the
        # model cannot silently fall back to an unrestricted parameter search.
        spec["shape_spec"] = {
            "version": "task-contract-stage-v1",
            "source": str(Path(base_path).resolve()),
            "sha256": digest(base_path),
            "task_key": task.key,
            "shape_ids": [row["shape_id"] for row in rows],
        }
        spec["active_stage"] = stage
    if hardware_snapshot is not None:
        hardware_path = Path(hardware_snapshot).resolve()
        expected_pci = base.get("device", {}).get("pci_bus_id") if isinstance(base.get("device"), dict) else None
        expected_arch = base.get("device", {}).get("arch") if isinstance(base.get("device"), dict) else None
        snapshot = load_snapshot(hardware_path, expected_pci=expected_pci, expected_arch=expected_arch)
        spec["hardware_snapshot"] = {
            "source": ref(hardware_path),
            "canonical_sha256": snapshot_digest(snapshot),
            "schema_version": snapshot["schema_version"],
            "pci_bus_id": snapshot["identity"]["pci_bus_id"],
            "arch": snapshot["identity"]["arch"],
        }
    if target_shape is not None:
        matches = [row for row in rows if row["shape_id"] == target_shape]
        if not isinstance(target_shape, str) or len(matches) != 1:
            raise ValueError("target_shape must name one registered timing shape")
        axes = list(task.dimensions)
        values = [matches[0][axis] for axis in axes]
        spec["target_shape"] = {"shape_id": target_shape, "axes": axes, "values": values,
                                "key": "x".join(map(str, values))}
    if type(library_feedback) is not bool:
        raise ValueError("library_feedback must be boolean")
    if library_feedback:
        if mode == "F0" or not operator_skill or target_shape is None:
            raise ValueError("library feedback requires a timing-enabled target and operator skill")
        spec["library_feedback"] = True
    if type(history_feedback) is not bool or (history_feedback and history_record is None):
        raise ValueError("history_feedback requires a registered history_record")
    if history_record is not None:
        if not isinstance(history_record, str):
            raise ValueError("history_record must be a registered identifier")
        spec["history_record"] = history_record
        spec["history_feedback"] = history_feedback
    if profile and mode in ("F2","F3"):
        _, path, _, _, owner, _ = load_profile_context(profile)
        if path != base_path or owner.id != parent.id:
            raise ValueError("initial profile does not belong to baseline")
        spec["profile"] = ref(Path(profile) / "metadata.json")
    if comparison_profile is not None:
        if spec["profile"] is None or target_shape is None:
            raise ValueError("comparison Profile requires F2/F3, an initial Profile and a target shape")
        spec["comparison_profile"] = ref(Path(comparison_profile) / "metadata.json")
    if type(operator_skill) is not bool:
        raise ValueError("operator_skill must be boolean")
    if hardware_snapshot is not None and operator_skill and target_speedup is None:
        target_speedup = 1.5
    if target_speedup is not None:
        if hardware_snapshot is None or not operator_skill:
            raise ValueError("target_speedup requires a bound hardware snapshot and operator skill")
        spec["target_speedup"] = float(target_speedup)
    if type(repair_feedback) is not bool and repair_feedback != "v2":
        raise ValueError("repair_feedback must be boolean or v2")
    if type(repair_first) is not bool:
        raise ValueError("repair_first must be boolean")
    if repair_first:
        spec["repair_first"] = True
    if repair_feedback:
        spec["repair_feedback"] = "v1" if repair_feedback is True else "v2"
    if canonical_context:
        spec["canonical_context"] = True
    if continuous_inheritance:
        # Keep campaign configuration immutable.  Mutable round history lives
        # in state["lineage"], so resuming the same campaign does not look like
        # a different set of start arguments.
        spec["inheritance"] = {"mode": CONTINUOUS_INHERITANCE, "stage": stage}
    if strategy_space:
        if not operator_skill or not continuous_inheritance:
            raise ValueError("strategy_space requires operator_skill and continuous_inheritance")
        spec["strategy_space"] = True
        spec["strategy_space_version"] = STRATEGY_SPACE_VERSION
    if deterministic_stop:
        spec["deterministic_stop"] = True
    if lifecycle_feedback:
        if mode != "F3" or matched_actions:
            raise ValueError("source lifetime feedback requires a separate F3 source campaign")
        spec["lifecycle_feedback"] = True
    if model_seed is not None:
        if type(model_seed) is not int or not 0 <= model_seed < 2**31:
            raise ValueError("invalid model sampling seed")
        spec["model_seed"] = model_seed
    if matched_actions:
        spec["matched_actions"] = True
    if review:
        spec["review"] = True
    candidates = {parent.id: {"evaluation": ref(base_path), "manifest": parent.manifest_sha256,
                               "files": parent.manifest["files"], "valid": True}}
    history = []
    if session:
        val = record(directory / "validation.json")
        child = approved_candidate(directory, old, val["reviewed_patch_sha256"])
        candidates[child.id] = {"evaluation": ref(val["evaluation"]), "manifest": child.manifest_sha256,
                                "files": child.manifest["files"], "valid": val["evaluation_status"] == "provisional_pass"}
        history.append({"kind": "reviewed_round", "parent_id": parent.id, "candidate_id": child.id,
                        "evidence": ref(directory / "validation.json"),
                        "visible": json.loads(request["messages"][-1]["content"])["previous_round"]})
    with device_slot(folder / ".lock"):
        path = folder / "campaign.json"
        if path.exists():
            state = record(path)
            bound_spec = state["spec"].copy()
            bound_spec.pop("target_scope_guidance", None)
            bound_spec.pop("frozen_library", None)
            bound_spec.pop("frozen_regression", None)
            bound_spec.pop("frozen_profile_comparison", None)
            bound_prior = bound_spec.pop("operator_skill", None)
            # Campaigns created before hardware snapshots remain resumable.  A
            # new campaign always freezes the snapshot above, while an old
            # campaign keeps its original context and is marked legacy.
            if "hardware_snapshot" not in state["spec"]:
                spec.pop("hardware_snapshot", None)
            if "scoring_image" not in state["spec"]:
                spec.pop("scoring_image", None)
            if bound_spec != spec or operator_skill != (bound_prior is not None):
                raise ValueError("campaign ID already bound to different inputs")
            return state
        if history_record is not None:
            from agent.source_history import freeze
            spec["frozen_regression"] = freeze(history_record, base, spec.get("target_shape"), mode)
        if library_feedback:
            from agent.library_feedback import lookup
            target = spec["target_shape"]
            spec["frozen_library"] = lookup(task.key, target["axes"], target["values"], base["device"]["pci_bus_id"])
        if operator_skill:
            spec["operator_skill"] = operator_prior(task.key)
        if comparison_profile is not None:
            from agent.profile_comparison import compare
            comparison = compare(profile, comparison_profile)
            if comparison["identity"]["shape_id"] != target_shape:
                raise ValueError("comparison Profile differs from the campaign target shape")
            spec["frozen_profile_comparison"] = comparison
        if target_shape is not None:
            spec["target_scope_guidance"] = True
        state = {"feedback_version":3,"id": task_id, "spec": spec, "task": task.key, "baseline": parent.id, "best": parent.id,
                 "shape_ids": [r["shape_id"] for r in rows], "started": time.time(), "status": "ready",
                 "used": {k:0 for k in LIMITS if k != "wall"}, "candidates": candidates,
                 "history": history, "turns": [], "pending": None}
        if continuous_inheritance:
            state["lineage"] = initial_lineage(parent.id, stage)
        save(path, state)
        return state

def repair_target(s):
    """Use the most recent attempted source when its compiler or numerical evaluation failed."""
    if not s["spec"].get("repair_first"):
        return None
    for event in reversed(s["history"]):
        kind = event["kind"]
        if kind not in ("operation_failed", "patch_result", "reviewed_round"):
            continue
        cid = event.get("candidate_id")
        row = s["candidates"].get(cid, {})
        if not cid or row.get("valid") is not False:
            return None
        result = event.get("visible")
        if kind == "operation_failed":
            if not isinstance(result, dict) or result.get("stage") != "compile":
                return None
        return cid
    return None


def allowed(s):
    mode, limits, used = s["spec"]["mode"], s["spec"]["limits"], s["used"]
    if repair_target(s):
        return ["stop","repair"] if used["patch"] < limits["patch"] else ["stop"]
    actions = ["stop"]
    if used["patch"] < limits["patch"]:
        actions.append("patch")
        if any(not c["valid"] for c in s["candidates"].values()):
            actions.append("repair")
    if s["spec"].get("matched_actions"):
        return actions
    if mode in ("F2","F3") and used["profile"] < limits["profile"]:
        actions.append("profile")
    if mode != "F0" and used["pair"] < limits["pair"]:
        actions.append("remeasure")
    return actions

def context(s):
    spec = s["spec"]
    root_base_path, root_base, _ = evaluation_report(checked(spec["baseline"]))
    parent_id = current_parent(s) if continuous_enabled(s.get("spec")) else s["baseline"]
    task, shape_rows = observation_task(root_base, full=True)
    parent = CandidateStore().load(parent_id, task_key=task.key, task_hash=root_base["task_hash"])
    # The initial report remains the attribution baseline.  The model context
    # must use the current incumbent's own evaluation and timing so that every
    # stage reasons about the code it actually inherits.
    base_path = root_base_path
    base = root_base
    if continuous_enabled(s.get("spec")) and parent_id != s["baseline"]:
        parent_report_ref = s["candidates"].get(parent_id, {}).get("evaluation")
        if not parent_report_ref:
            raise ValueError("continuous incumbent has no evaluation evidence")
        current_path, current_report, _ = evaluation_report(checked(parent_report_ref))
        if current_report.get("task_hash") != root_base.get("task_hash"):
            raise ValueError("continuous incumbent evaluation belongs to another task")
        base_path, base = current_path, current_report
    hardware = None
    hardware_evidence = None
    if spec.get("hardware_snapshot"):
        bound = spec["hardware_snapshot"]
        source = checked(bound["source"])
        hardware = load_snapshot(source, expected_pci=bound.get("pci_bus_id"), expected_arch=bound.get("arch"))
        bound_digest = bound.get("canonical_sha256")
        if snapshot_digest(hardware) != bound_digest and legacy_snapshot_digest(hardware) != bound_digest:
            raise ValueError("hardware snapshot changed")
        hardware_evidence = "hardware:" + bound["canonical_sha256"][:16]
    profile, facts = None, None
    if spec["profile"]:
        candidate_profile = checked(spec["profile"]).parent
        profile_task, _, _, _, profile_parent, profile_facts = load_profile_context(candidate_profile)
        if profile_parent.id == parent.id:
            profile, facts = candidate_profile, profile_facts
        elif continuous_enabled(spec):
            # A Profile from an older parent is diagnostic history, not current
            # parent evidence.  Force a fresh profile after promotion.
            payload_profile_binding = {
                "status": "stale_parent",
                "profile_candidate_id": profile_parent.id,
                "current_parent_id": parent.id,
                "refresh_required": True,
            }
        else:
            raise ValueError("Profile owner differs from the campaign parent")
    mode = spec["mode"]
    view = "F1" if mode in ("F2","F3") and profile is None else mode
    payload, ids = proposal_context(task, base, parent, facts, mode=view, profile=profile,
                                   allow_patch=True, instruction=spec["focus"])
    payload.pop("requested_action")
    if "target_shape" in spec:
        payload["target_shape"] = {**spec["target_shape"],
                                   "requirement": "Change only this registered device graph relative to the campaign baseline."}
    if spec.get("target_scope_guidance") or spec.get("frozen_library") is not None:
        axes = spec["target_shape"]["axes"]
        values = spec["target_shape"]["values"]
        payload["target_shape"]["implementation_check"] = (
            f"Dispatch on exact compile-time {axes} == {values} in the build entry. "
            "Use a separate specialization for the modified kernel and leave the original "
            "builder and non-target graph intact. An edit to a loop shared by all shapes "
            "changes every graph that compiles it and will fail the scope gate."
        )
    if "operator_skill" in spec:
        payload["operator_skill_prior"] = spec["operator_skill"]
    route_shape = spec.get("target_shape")
    payload["hardware_context"] = {
        "status": "bound" if hardware is not None else "unknown",
        "evidence_id": hardware_evidence,
        "snapshot_sha256": spec.get("hardware_snapshot", {}).get("canonical_sha256") if hardware else None,
        "snapshot": hardware if hardware is not None else {
            "identity": {}, "limits": {}, "software": {},
            "kernel_static": {}, "kernel_dynamic": {},
            "field_status": "unknown",
        },
        "route": hardware_route(task.key, hardware, shape=route_shape),
        "measurement_policy": {
            "static_mmac_is_not_dynamic": True,
            "unknown_fields": "preserve null or unknown",
            "prediction_source": "prediction",
        },
    }
    guidance_shapes = []
    for row in shape_rows:
        guidance_shapes.append({"shape_id": row.get("shape_id") or row.get("case_id"), **row})
    parent_bindings = {}
    profiles = {}
    if spec.get("shape_spec") or continuous_enabled(spec):
        payload["stage_card"] = build_stage_card(
            spec.get("active_stage", "algorithm_structure"), task.key, s["shape_ids"],
            hardware_evidence_ids=[hardware_evidence] if hardware_evidence else [])
        route = payload["hardware_context"]["route"]
        card = payload["stage_card"]
        axes = route["operator_constraints"].get("allowed_axes", route["single_change_axes"])
        if card["stage"] == "algorithm_structure":
            axes = ["algorithm_family", *axes]
            if route["selected_route"] == "resource_pressure":
                axes.append("reduction_structure")
        if card["stage"] == "dispatch_validation":
            axes = card["allowed_changes"]
        route["single_change_axes"] = [axis for axis in card["allowed_changes"] if axis in axes]
        card["allowed_changes"] = route["single_change_axes"]
        payload["role_prompts"] = build_role_prompts(payload["stage_card"])
        payload["shape_registry"] = spec.get("shape_spec", {
            "version": "task-contract-stage-v1",
            "task_key": task.key,
            "shape_ids": list(s["shape_ids"]),
        })
    if hardware is not None:
        bindings = {}
        for candidate_id, row in s["candidates"].items():
            evaluation = row.get("evaluation")
            if not evaluation:
                continue
            evaluation_path = checked(evaluation)
            evaluation_data = record(evaluation_path)
            bindings[candidate_id] = {
                "evaluation_sha256": digest(evaluation_path),
                "pci_bus_id": evaluation_data.get("device", {}).get("pci_bus_id"),
                "plan": evaluation_data.get("plan"),
                "device_package_sha256": (evaluation_data.get("device_packages") or {}).get(candidate_id),
                "compile_status": evaluation_data.get("compile", {}).get("status"),
                "correctness_status": evaluation_data.get("correctness", {}).get("status"),
                "kernel_static": evaluation_data.get("kernel_static") if isinstance(evaluation_data.get("kernel_static"), dict) else None,
                "kernel_dynamic": evaluation_data.get("kernel_dynamic") if isinstance(evaluation_data.get("kernel_dynamic"), dict) else None,
            }
        payload["hardware_context"]["candidate_bindings"] = bindings
        parent_bindings = {row["shape_id"]: {"candidate_id": parent.id, **bindings[parent.id]}
                           for row in guidance_shapes}
        if facts and mode in ("F2", "F3"):
            profiles[facts["shape_id"]] = {"candidate_id": parent.id,
                                           "metadata_sha256": spec["profile"]["sha256"]}
    hardware_plan = build_hardware_plan(
        hardware, task.key, guidance_shapes, parent_bindings=parent_bindings, profiles=profiles,
        target_speedup=spec.get("target_speedup"))
    payload["hardware_context"]["hardware_plan"] = hardware_plan
    if spec.get("strategy_space"):
        payload["strategy_space"] = build_strategy_space(
            task.key,
            payload.get("stage_card", {}).get("stage", spec.get("active_stage", "algorithm_structure")),
            shape_policy=hardware_plan.get("shape_policy", ()),
            hardware_route=payload["hardware_context"]["route"],
        )
        payload["cost_model_context"] = build_cost_context(
            payload["strategy_space"], s.get("history", ()), target=spec.get("target_speedup"))
    if spec.get("frozen_library") is not None:
        payload["external_library_comparison"] = spec["frozen_library"]
    payload.update(feedback_mode=mode, allowed_actions=allowed(s), shape_ids=s["shape_ids"],
                   baseline_id=s["baseline"], initial_baseline_id=s["baseline"],
                   incumbent_id=parent.id, files_parent_id=parent.id, candidates={}, history=[],
                   remaining={k:spec["limits"][k]-v for k,v in s["used"].items()})
    if continuous_enabled(spec):
        payload["inheritance"] = {
            "version": CONTINUOUS_INHERITANCE,
            "root_g0_id": s["lineage"]["root_g0_id"],
            "incumbent_id": parent.id,
            "stage": s["lineage"]["stage"],
            "rounds": len(s["lineage"]["rounds"]),
            "profile_binding": locals().get("payload_profile_binding", {"status": "current_parent"}),
            "rule": "patch and repair must use incumbent_id as parent_id; rejected candidates never become parents",
        }
    if spec.get("shape_spec") and not payload["stage_card"]["allowed_changes"]:
        payload["allowed_actions"] = [a for a in payload["allowed_actions"] if a not in ("patch", "repair")]
    if mode == "F0":
        payload["remaining"].pop("pair",None)
    owners = {identifier:[parent.id] for identifier in ids}
    if hardware_evidence:
        ids.add(hardware_evidence)
        owners[hardware_evidence] = [parent.id]
    if "frozen_profile_comparison" in spec:
        from agent.profile_comparison import compare
        comparison = compare(profile, checked(spec["comparison_profile"]).parent)
        if comparison != spec["frozen_profile_comparison"]:
            raise ValueError("frozen Profile comparison changed")
        identifier = "historical-profile:" + comparison["candidate"]["analysis_sha256"][:16]
        payload["historical_profile_comparison"] = {"id": identifier, **comparison}
        ids.add(identifier)
        owners[identifier] = [parent.id, comparison["candidate"]["candidate"]]
    if spec.get("history_feedback"):
        from agent.source_history import records
        frozen = spec["frozen_regression"]
        observations = []
        for entry in records(frozen):
            packet = entry["packet"]
            observation = packet["observation"]
            identifier = "historical-screen:" + packet["sha256"][:16]
            observations.append({"id": identifier, **observation})
            ids.add(identifier)
            owners[identifier] = [observation["parent"], observation["measured_candidate"]]
        if "records" in frozen:
            payload["historical_screens"] = observations
        else:
            payload["historical_screen"] = observations[0]
    for cid, row in s["candidates"].items():
        c = CandidateStore().load(cid, task_key=task.key, task_hash=base["task_hash"])
        if c.manifest_sha256 != row["manifest"]:
            raise ValueError("candidate changed")
        source_id = f"source:{cid[:16]}"
        ids.add(source_id)
        owners[source_id] = [cid]
        payload["candidates"][cid] = {"manifest_sha256":row["manifest"],"source_evidence":source_id,"valid":row["valid"], "files": {k:v.decode() for k,v in c.files.items()}
                                      if cid != parent.id else "see files"}
        if spec.get("lifecycle_feedback") and row.get("evaluation"):
            from analysis.device_resources import source_feedback
            evaluation = record(checked(row["evaluation"]))
            if evaluation["source_candidate_id"] != cid:
                raise ValueError("resource evaluation belongs to another candidate")
            view = source_feedback(evaluation)
            if view["available"]:
                evidence_id = "resources:" + cid[:16]
                view["id"] = evidence_id
                ids.add(evidence_id)
                owners[evidence_id] = [cid]
            payload["candidates"][cid]["source_lifetimes"] = view
    for i,event in enumerate(s["history"]):
        if "evidence" in event:
            checked(event["evidence"])
        evidence_id = "history:" + str(i+1)
        payload["history"].append({"id":evidence_id, "kind":event["kind"],
                                   "candidate_id":event.get("candidate_id"),
                                   "strategy_id":event.get("strategy_id"),
                                   "result":event["visible"]})
        ids.add(evidence_id)
        owner = event.get("candidate_id")
        owners[evidence_id] = ([parent.id,owner] if event["kind"] in ("reviewed_round","remeasure")
                               else [owner] if owner else [])
    if s.get("feedback_version",1) >= 2:
        payload["execution_guidance"] = (
            "build 显式传入 plan 中的参数。编辑前追踪真正生效的表达式。"
            "根据观测评估已有策略和新的内核实现，说明改变的设备计算、访存或启动。"
            "device_change 记录各形状的编译结果；等价版本请转向新的源码假设。"
            "若有退化形状，优先分析受影响形状并保留其他形状的有效路径。")
        target = repair_target(s)
        if target:
            payload["repair_target"] = target
            payload["execution_guidance"] += " 本轮修复指定失败候选。编辑使用 candidates[repair_target].files 并引用该候选证据，也可说明原因并停止。"
        for cid, row in s["candidates"].items():
            eligible = list(payload["allowed_actions"])
            if not row["valid"] or row.get("equivalent_to") or row.get("outcome") == "target_scope_mismatch":
                eligible = [a for a in eligible if a not in ("profile","remeasure")]
            if row["valid"] and "repair" in eligible:
                eligible.remove("repair")
            if target and cid != target:
                eligible = [action for action in eligible if action != "repair"]
            payload["candidates"][cid]["allowed_actions"] = eligible
            if row.get("equivalent_to"):
                payload["candidates"][cid]["equivalent_to"] = row["equivalent_to"]
    if spec.get("repair_feedback") == "v1" and s["history"]:
        payload["repair_feedback"] = {
            "version": 1,
            "citations": "选择 parent_id 后先引用该候选的 source_evidence 或其他属于它的证据。"
                         "把来自其他候选的引用同时列在 evidence_ids 和 comparison_evidence_ids；"
                         "只有本候选引用时后者填空数组。归属为空的校验消息可指导填写，无需引用。",
        }
    if spec.get("repair_feedback") == "v2":
        payload["repair_feedback"] = {
            "version": 2,
            "citations": "一次列出用到的 evidence_ids，至少一项须属于所选 parent_id。控制器按本轮归属区分父版、对照和过程记录。",
        }
    payload["evidence_owners"] = owners
    payload["evidence_ids"] = sorted(ids)
    if spec.get("canonical_context"):
        payload = json.loads(json.dumps(payload,sort_keys=True,ensure_ascii=False,allow_nan=False))
    return payload

def validate(decision, payload):
    if not isinstance(decision, dict) or decision.get("action") not in payload["allowed_actions"]:
        raise ValueError("choose one allowed action from "+", ".join(payload["allowed_actions"]))
    kind, cid = decision["action"], decision.get("parent_id")
    if not isinstance(cid,str) or cid not in payload["candidates"]:
        raise ValueError("parent_id must identify one supplied candidate")
    if (kind in ("patch", "repair") and payload.get("inheritance", {}).get("version") == CONTINUOUS_INHERITANCE
            and cid != payload.get("incumbent_id")):
        raise ValueError("continuous campaign requires the current incumbent parent")
    choices = payload["candidates"][cid].get("allowed_actions",payload["allowed_actions"])
    if kind not in choices:
        raise ValueError("available actions for this parent: "+", ".join(choices))
    citations = decision.get("evidence_ids")
    if (not isinstance(citations,list) or not citations or
            any(not isinstance(v,str) or v not in payload["evidence_ids"] for v in citations)):
        raise ValueError("unknown or missing evidence ID")
    if kind in ("patch","repair") and payload.get("repair_feedback", {}).get("version") == 2:
        if "comparison_evidence_ids" in decision:
            raise ValueError("supply citations once in evidence_ids")
        if not any(cid in payload["evidence_owners"][v] for v in citations):
            raise ValueError("include evidence belonging to the selected parent")
    elif kind in ("patch","repair"):
        foreign = {v for v in citations if cid not in payload["evidence_owners"][v]}
        declared = decision.get("comparison_evidence_ids",[])
        if not isinstance(declared,list) or set(declared) != foreign or foreign == set(citations):
            if payload.get("repair_feedback"):
                source = payload["candidates"][cid]["source_evidence"]
                raise ValueError(f"Include parent evidence such as {source} in evidence_ids. "
                                 f"For your submitted evidence_ids, comparison_evidence_ids must equal {sorted(foreign)}. "
                                 "You may omit procedural history from both lists.")
            raise ValueError("patch must cite its parent and identify evidence from other versions as comparison")
    if not isinstance(decision.get("reason"),str) or not decision["reason"].strip():
        raise ValueError("missing reason")
    if kind in ("patch", "repair") and payload.get("hardware_context", {}).get("status") == "bound":
        route = payload["hardware_context"]["route"]
        mechanism = decision.get("mechanism")
        selected_route = decision.get("route")
        shape_ids = decision.get("shape_ids")
        hardware_ids = decision.get("hardware_evidence_ids")
        prediction = decision.get("resource_prediction")
        if mechanism not in route.get("allowed_mechanisms", []) or mechanism not in MECHANISMS:
            raise ValueError("patch must choose one allowed hardware mechanism")
        if selected_route not in route.get("allowed_mechanisms", []):
            raise ValueError("patch route is not allowed for this hardware context")
        if (not isinstance(shape_ids, list) or not shape_ids
                or any(shape not in payload["shape_ids"] for shape in shape_ids)):
            raise ValueError("shape_ids must reference registered campaign shapes")
        if (not isinstance(hardware_ids, list) or not hardware_ids
                or any(item not in payload["evidence_ids"] for item in hardware_ids)):
            raise ValueError("hardware_evidence_ids must reference current evidence")
        expected_hardware_id = payload["hardware_context"].get("evidence_id")
        if expected_hardware_id not in hardware_ids:
            raise ValueError("hardware evidence must cite the frozen snapshot")
        if (not isinstance(prediction, dict) or prediction.get("source") != "prediction"):
            raise ValueError("resource_prediction must be explicitly marked as prediction")
        if _contains_measurement_claim(prediction):
            raise ValueError("resource_prediction cannot claim measured values")
        _validate_hardware_plan(decision.get("hardware_plan"), payload, route, shape_ids)
        if payload.get("shape_registry"):
            if set(shape_ids) != set(decision.get("affected_shapes", [])):
                raise ValueError("shape_ids must match affected_shapes")
            if any(row["mechanism"] != mechanism for row in decision["hardware_plan"]["shape_policy"]):
                raise ValueError("all shape policies must use the selected mechanism")
    if kind in ("patch", "repair") and payload.get("strategy_space"):
        validate_strategy_decision(decision, payload["strategy_space"],
                                   shape_ids=decision.get("shape_ids", ()))
    if kind in ("patch", "repair") and payload.get("shape_registry"):
        from optimization.stage_protocol import validate_stage_decision
        validate_stage_decision(decision, payload["stage_card"])
    if kind in ("profile","remeasure") and (not payload["candidates"][cid]["valid"]
            or decision.get("shape_id") not in payload["shape_ids"]):
        raise ValueError("measurement requires a validated candidate and development shape")
    return kind, cid

def decision_schema(payload):
    text = {"type":"string"}
    citations = {"type":"array","items":{"type":"string","enum":payload["evidence_ids"]},"minItems":1}
    edit = {"type":"object","properties":{k:text for k in ("path","before","after")},
            "required":["path","before","after"],"additionalProperties":False}
    branches = []
    # A strategy-bound campaign is an active search, rather than an advisory
    # conversation.  When at least one registered strategy is available and
    # the current parent can still be edited, guided decoding must not expose
    # ``stop`` as a choice.  The old schema allowed the model to spend its
    # entire budget returning a well-formed but useless early stop.  We still
    # expose stop after the patch budget is exhausted, or when the strategy
    # menu is empty, so infrastructure and exhausted-search exits remain
    # representable.
    strategy_patch_required = bool(
        payload.get("strategy_space", {}).get("strategies")
        and "patch" in payload.get("allowed_actions", ())
        and any("patch" in row.get("allowed_actions", payload.get("allowed_actions", ()))
                for row in payload.get("candidates", {}).values())
    )
    schema_actions = [kind for kind in payload["allowed_actions"]
                      if not (strategy_patch_required and kind == "stop")]
    for kind in schema_actions:
        parents = [cid for cid,row in payload["candidates"].items() if kind in row["allowed_actions"]]
        if not parents:
            continue
        fields = {"action":{"enum":[kind]},"parent_id":{"enum":parents},"reason":text,"evidence_ids":citations}
        required = list(fields)
        if kind in ("patch","repair"):
            fields.update(hypothesis=text,expected_observation=text,falsification=text,
                          edits={"type":"array","items":edit,"minItems":1,"maxItems":8})
            required.extend(("hypothesis","expected_observation","falsification","edits"))
            if payload.get("shape_registry"):
                fields.update(
                    stage={"enum": [payload["stage_card"]["stage"]]},
                    role={"enum": ["profile", "plan", "code", "debug"]},
                    affected_shapes={"type": "array", "items": {"enum": payload["shape_ids"]}, "minItems": 1},
                    unchanged_shapes={"type": "array", "items": {"enum": payload["shape_ids"]}},
                    risk_shapes={"type": "array", "items": {"enum": payload["shape_ids"]}},
                    candidate_scope={"enum": CANDIDATE_SCOPES},
                    stop_if={"type": "array", "items": text, "minItems": 1},
                )
                required.extend(("stage", "role", "affected_shapes", "unchanged_shapes", "risk_shapes", "candidate_scope", "stop_if"))
            if payload.get("hardware_context", {}).get("status") == "bound":
                route = payload["hardware_context"]["route"]
                # Keep the nested hardware plan constrained at generation time.
                # The validator below enforces cross-field ownership and shape
                # coverage.  This schema supplies the structural contract so
                # the model does not spend a turn producing the legacy compact
                # object form of shape_policy.
                bottleneck_plan = {
                    "type": "object",
                    "properties": {
                        "kind": {"enum": route["bottleneck_kinds"]},
                        "why_now": text,
                        "evidence_ids": citations,
                    },
                    "required": ["kind", "why_now", "evidence_ids"],
                    "additionalProperties": True,
                }
                single_change_plan = {
                    "type": "object",
                    "properties": {
                        "axis": {"enum": route["single_change_axes"]},
                        "before": text,
                        "after": text,
                    },
                    "required": ["axis", "before", "after"],
                    "additionalProperties": True,
                }
                shape_policy_item = {
                    "type": "object",
                    "properties": {
                        "shape_ids": {"type": "array", "items": {"enum": payload["shape_ids"]}, "minItems": 1},
                        "mechanism": {"enum": route["allowed_mechanisms"]},
                        "predicate": text,
                        "fallback": text,
                    },
                    "required": ["shape_ids", "mechanism", "predicate", "fallback"],
                    "additionalProperties": True,
                }
                dispatch_plan = {
                    "type": "object",
                    "properties": {
                        "predicate": text,
                        "fallback": text,
                        "holdout_shape_ids": {"type": "array", "items": {"enum": payload["shape_ids"]}},
                    },
                    "required": ["predicate", "fallback"],
                    "additionalProperties": True,
                }
                hardware_plan = {
                    "type": "object",
                    "properties": {
                        "bottleneck": bottleneck_plan,
                        "single_change": single_change_plan,
                        "shape_policy": {"type": "array", "items": shape_policy_item, "minItems": 1},
                        "dispatch": dispatch_plan,
                        "stop_if": {"type": "array", "items": text, "minItems": 1},
                    },
                    "required": ["bottleneck", "single_change", "shape_policy", "dispatch", "stop_if"],
                    "additionalProperties": True,
                }
                fields.update(
                    mechanism={"enum": route["allowed_mechanisms"]},
                    route={"enum": route["allowed_mechanisms"]},
                    shape_ids={"type":"array", "items":{"enum":payload["shape_ids"]}, "minItems":1},
                    hardware_evidence_ids={"type":"array", "items":citations["items"], "minItems":1},
                    resource_prediction={"type":"object", "properties":{"source":{"const":"prediction"}},
                                         "required":["source"], "additionalProperties":True},
                    hardware_plan=hardware_plan,
                )
                required.extend(("mechanism","route","shape_ids","hardware_evidence_ids","resource_prediction", "hardware_plan"))
            strategy_variants = None
            if payload.get("strategy_space"):
                strategies = payload["strategy_space"]["strategies"]
                strategy_ids = [row["id"] for row in strategies]
                fields["strategy_id"] = {"enum": strategy_ids}
                required.append("strategy_id")
                # Keep each strategy alternative as a complete root object.
                # A nested oneOf made the Qwen/vLLM guided decoder emit only
                # strategy fields and omit the outer action/parent/edits.
                strategy_variants = []
                for strategy in strategies:
                    available = list(strategy.get("available_shape_ids", ()))
                    variant_fields = dict(fields)
                    variant_fields.update({
                        "strategy_id": {"const": strategy["id"]},
                        "mechanism": {"const": strategy["mechanism"]},
                        "route": {"const": strategy["mechanism"]},
                        # Bind the complete registered group instead of only
                        # constraining its members.  The model previously
                        # mixed a subset into shape_ids while describing a
                        # different affected group in hardware_plan.
                        "shape_ids": {"const": available},
                    })
                    if payload.get("shape_registry"):
                        variant_fields["affected_shapes"] = {"const": available}
                        variant_fields["unchanged_shapes"] = {
                            "const": [shape for shape in payload["shape_ids"] if shape not in available]
                        }
                    if "hardware_plan" in variant_fields:
                        import copy
                        plan = copy.deepcopy(variant_fields["hardware_plan"])
                        single_change = plan.setdefault("properties", {}).setdefault("single_change", {})
                        single_change.setdefault("properties", {})["axis"] = {
                            "enum": list(strategy.get("allowed_axes", ()))
                        }
                        variant_fields["hardware_plan"] = plan
                    strategy_variants.append((variant_fields, list(required)))
            if payload.get("repair_feedback", {}).get("version") != 2:
                fields["comparison_evidence_ids"] = {"type":"array","items":citations["items"]}
                # The runtime validator always needs the foreign-evidence
                # partition for a patch.  Making it mandatory in guided
                # decoding prevents a valid source proposal from being
                # discarded merely because the model omitted an empty list.
                required.append("comparison_evidence_ids")
            if strategy_variants:
                # The comparison citation field is added after the strategy
                # alternatives are assembled.  Copy it into every complete
                # root branch so the expanded schema keeps the same contract
                # as the non-strategy patch branch.
                for variant_fields, variant_required in strategy_variants:
                    if "comparison_evidence_ids" in fields:
                        variant_fields["comparison_evidence_ids"] = fields["comparison_evidence_ids"]
                    for field in required:
                        if field not in variant_required:
                            variant_required.append(field)
        if kind in ("profile","remeasure"):
            fields["shape_id"] = {"enum":payload["shape_ids"]}
            required.append("shape_id")
        if kind in ("patch", "repair") and strategy_variants:
            for variant_fields, variant_required in strategy_variants:
                branches.append({"type": "object", "properties": variant_fields,
                                 "required": variant_required, "additionalProperties": False})
        else:
            branches.append({"type":"object","properties":fields,"required":required,"additionalProperties":False})
    return {"anyOf":branches}


def decision_system(payload):
    if payload.get("repair_feedback", {}).get("version") == 2:
        return SYSTEM.replace("若使用另一父版本的观测作对照，请逐条列入 comparison_evidence_ids，且引用当前父版本至少一项证据。",
                              "用 evidence_ids 引用选定父版本至少一项证据。其余引用按证据归属自动登记。")
    return SYSTEM


def ask(s, folder):
    payload = context(s)
    schema = decision_schema(payload) if s.get("feedback_version",1) >= 3 else None
    model = record(checked(s["spec"]["config"]))["model"]
    if "model_seed" in s["spec"]:
        model = {**model, "seed":s["spec"]["model_seed"]}
    advisor = Advisor(model, system=decision_system(payload), response_schema=schema)
    sent, response = folder / "request.json", folder / "response.json"
    if sent.exists() and record(sent) != advisor.request_data(payload):
        raise ValueError("outbound request changed")
    if response.exists():
        decision, _ = advisor.parse_response(read(response), sent.stat().st_size)
    elif sent.exists():
        raise ConnectionError("model result unknown after dispatch")
    else:
        decision, _ = advisor.propose(payload, folder, remaining(s))
    kind, cid = validate(decision, payload)
    item = {"kind":kind,"candidate_id":cid,"reason":decision["reason"],"decision":ref(response)}
    for field in ("mechanism", "route", "strategy_id", "shape_ids", "hardware_evidence_ids", "resource_prediction", "hardware_plan",
                  "stage", "role", "affected_shapes", "unchanged_shapes", "risk_shapes", "candidate_scope", "stop_if"):
        if field in decision:
            item[field] = decision[field]
    if kind in ("patch","repair"):
        enhanced = s["spec"].get("repair_feedback") == "v2"
        if enhanced:
            from agent.source_repair_feedback import citation_binding
            item["citations"] = citation_binding(cid, decision["evidence_ids"], payload["evidence_owners"])
            save(folder/"citations.json", item["citations"])
        parent = CandidateStore().load(cid)
        proposal = {k:decision.get(k) for k in ("reason","hypothesis","evidence_ids","expected_observation","falsification","edits")}
        patch = proposal_patch({**proposal, "action": "patch"}, parent.files, set(payload["evidence_ids"]),
                               allow_patch=True, explain_matches=enhanced,
                               infer_line_endings=s.get("feedback_version", 1) >= 3)
        (folder/"proposal.diff").write_bytes(patch)
        shape_binding = s.get("spec", {}).get("shape_spec")
        shape_spec = (shape_binding.get("source")
                      if isinstance(shape_binding, dict)
                      and shape_binding.get("version") in (SHAPE_SPEC_VERSION, PAIRED_AGENT_SHAPE_SPEC_VERSION) else None)
        child = CandidateStore().apply(s["task"], cid, patch, shape_spec=shape_spec)
        from agent.source_preflight import validate_shape_scope, validate_sources
        shape_binding = s.get("spec", {}).get("shape_spec")
        if (isinstance(shape_binding, dict)
                and shape_binding.get("version") in (SHAPE_SPEC_VERSION, PAIRED_AGENT_SHAPE_SPEC_VERSION)
                and decision.get("candidate_scope") == "shape_family"):
            shape_registry = load_shape_spec(shape_binding["source"])
            validate_shape_scope(
                parent.files,
                child.files,
                decision,
                task_shapes(s["task"], spec=shape_registry),
            )
        checked_source=validate_sources(child.files,child.manifest["entry"])
        if enhanced:
            from agent.source_repair_feedback import grid_binding_hints
            checked_source["source_hints"] = grid_binding_hints(child.files)
        save(folder/"preflight.json",checked_source)
        item.update(child=child.id, manifest=child.manifest_sha256, patch=ref(folder/"proposal.diff"))
        duplicate = next((k for k,r in s["candidates"].items() if r["files"]==child.manifest["files"]),None)
        if duplicate:
            item["duplicate_of"] = duplicate
    if kind in ("remeasure","profile"):
        item["shape_id"] = decision["shape_id"]
    return item

def remaining(s):
    return max(0, s["started"] + s["spec"]["limits"]["wall"] - time.time())

def perform(s, folder, item):
    kind, cid = item["kind"], item["candidate_id"]
    if kind == "stop":
        s.update(status="stopped",reason=item["reason"])
        return
    if kind in ("patch","repair"):
        if continuous_enabled(s.get("spec")):
            require_parent(s, cid)
        child = CandidateStore().load(item["child"])
        checked(item["patch"])
        match = next((key for key,row in s["candidates"].items() if row["files"]==child.manifest["files"]
                      and row.get("introduced_by") != str(folder)),None)
        if match is not None:
            s["history"].append({"kind":"duplicate","candidate_id":cid,
                                 "strategy_id":item.get("strategy_id"),
                                 "visible":{"existing_candidate":match,
                                 "message":"identical source already attempted; choose another edit"}})
            return
        if continuous_enabled(s.get("spec")):
            rounds = s["lineage"]["rounds"]
            if not rounds or rounds[-1].get("outcome") != "pending":
                begin_round(s, parent_id=cid, stage=s["lineage"]["stage"], action=kind)
        if s["spec"].get("review") and item.get("approved_sha256") != item["patch"]["sha256"]:
            s.update(status="awaiting_review")
            return
        try:
            with device_slot(wait_seconds=min(900, max(0.1, remaining(s)))) as slot:
                checkpoint = lambda: save(location(s["id"])/"campaign.json",s)
                event = source_scoring.assess(s,folder,item,slot,checkpoint)
        except Exception:
            if continuous_enabled(s.get("spec")):
                finish_round(s, parent_id=cid, child_id=item.get("child"), outcome="operation_failed")
            raise
        if s["spec"]["mode"] != "F0":
            outcome = s["candidates"][item["child"]].get("outcome")
            if outcome:
                event["visible"]["outcome"] = outcome
        if continuous_enabled(s.get("spec")):
            outcome = s["candidates"][item["child"]].get("outcome", "unmeasured")
            finish_round(s, parent_id=cid, child_id=item.get("child"), outcome=outcome,
                         evidence=event.get("evidence"))
        if item.get("strategy_id"):
            event["strategy_id"] = item["strategy_id"]
        s["history"].append(event)
        return
    with device_slot(wait_seconds=min(900, max(0.1, remaining(s)))) as slot:
        if kind == "remeasure":
            proof,summary = source_scoring.pair(s,folder,"remeasure",s["baseline"],cid,slot,item["shape_id"])
            path = checked(proof)
        else:
            args = ["--baseline-report",str(checked(s["candidates"][cid]["evaluation"])),
                    "--shape-id",item["shape_id"],"--implementation","candidate"]
            path,data = source_scoring.stage(s,folder,"profile","runner.profile",args,[cid],slot)
            if data["status"] != "captured":
                raise ValueError("profile capture failed")
            _, _, _, _, parent, facts = load_profile_context(path.parent)
            if parent.id != cid:
                raise ValueError("Profile owner differs")
            summary = (facts if s["spec"]["mode"] == "F3" else
                       {"shape_id":item["shape_id"],"raw_profile":record(path.parent/"trace.json")})
    summary["execution_backend"] = "isolated-device"
    s["history"].append({"kind":kind,"candidate_id":cid,"visible":summary,"evidence":ref(path)})

def resume(task_id, *, model_turn=nullcontext, checkpoint=None, device_turn=nullcontext):
    from optimization.study_runtime import AdmissionExpired
    folder = location(task_id)
    path = folder / "campaign.json"
    with device_slot(folder/".lock"):
        s = record(path)
        from optimization.isolation import DEFAULT_IMAGE, IMAGE
        if s["spec"].get("scoring_image", DEFAULT_IMAGE) != IMAGE:
            raise ValueError("campaign scoring image differs from its frozen image")
        while s["status"] == "ready":
            if checkpoint:
                checkpoint()
            new_turn = s["pending"] is None
            if new_turn and s["spec"].get("deterministic_stop") and allowed(s) == ["stop"]:
                s.update(status="stopped", reason="only_stop_available")
                break
            number = len(s["turns"]) + 1 if new_turn else s["turns"][-1]["number"]
            work = folder / str(number)
            already_sent = s["pending"] == "model" and (work / "request.json").exists()
            if remaining(s) <= 0 and not already_sent:
                s.update(status="stopped", reason="wall_budget", pending=None)
                break
            if new_turn and s["used"]["model"] >= s["spec"]["limits"]["model"]:
                s.update(status="stopped", reason="model_budget")
                break
            if new_turn or s["pending"] == "model":
                try:
                    with (nullcontext() if already_sent else model_turn()):
                        if checkpoint:
                            checkpoint()
                        if new_turn:
                            s["used"]["model"] += 1
                            s["turns"].append({"number": number})
                            s["pending"] = "model"
                            save(path, s)
                        turn = s["turns"][-1]
                        work.mkdir(exist_ok=True)
                        item = ask(s, work)
                except AdmissionExpired as exc:
                    s.update(status="stopped", reason="model_admission_deadline", error=str(exc), pending=None)
                    break
                except (ValueError,KeyError,IndexError,TypeError) as exc:
                    if not s["turns"] or s["turns"][-1]["number"] != number:
                        raise
                    turn = s["turns"][-1]
                    turn["invalid"] = str(exc)[:500]
                    s["history"].append({"kind":"invalid_decision","visible":turn["invalid"]})
                    item = None
                except OSError as exc:
                    if not s["turns"] or s["turns"][-1]["number"] != number:
                        raise
                    turn = s["turns"][-1]
                    s.update(status="stopped", reason="model_result_unknown", error=str(exc)[:500])
                    item = None
                response = work / "response.json"
                turn["usage"] = reported_usage(response) if response.exists() else {}
                s["pending"] = "execute" if item else None
                if item:
                    turn["action"] = item
                    cost = {"repair":"patch","remeasure":"pair"}.get(item["kind"],item["kind"])
                    if cost in s["used"] and not item.get("duplicate_of"):
                        s["used"][cost] += 1
                save(path,s)
                if not item:
                    continue
            turn = s["turns"][-1]
            if checkpoint:
                checkpoint()
            try:
                with (nullcontext() if turn["action"]["kind"] == "stop" else device_turn()):
                    perform(s,work,turn["action"])
            except (RuntimeError,ValueError,OSError) as exc:
                if "slot is busy" in str(exc):
                    time.sleep(min(1,remaining(s)))
                    continue
                failed_id = turn["action"].get("child",turn["action"]["candidate_id"])
                if failed_id in s["candidates"]:
                    s["candidates"][failed_id]["last_error"] = str(exc)[:500]
                event = {"kind":"operation_failed","candidate_id":failed_id,
                         "strategy_id":turn.get("action", {}).get("strategy_id"),
                         "visible":str(exc)[:500]}
                if s["spec"].get("repair_feedback") in ("v1", "v2"):
                    event["visible"] = {"stage":turn["action"]["kind"],"category":"operation_failed"}
                    for owner, candidate in s["candidates"].items():
                        log = work / ("inspect-" + owner) / "process.log"
                        if str(exc).endswith(": " + str(log)) and log.is_file():
                            from agent.source_repair_feedback import compiler_failure
                            event.update(candidate_id=owner, evidence=ref(log),
                                         visible=compiler_failure(log, candidate["files"], version=s["spec"]["repair_feedback"]))
                            preflight = work/"preflight.json"
                            if (s["spec"]["repair_feedback"] == "v2" and owner == turn["action"].get("child")
                                    and preflight.is_file() and record(preflight).get("source_hints")):
                                event["visible"]["source_hints"] = record(preflight)["source_hints"]
                            break
                s["history"].append(event)
                turn["error"] = str(exc)[:500]
            if s["status"] != "awaiting_review":
                s["pending"] = None
            save(path,s)
        save(path,s)
        return s

def approve(task_id, patch_sha256):
    path = location(task_id) / "campaign.json"
    with device_slot(path.parent / ".lock"):
        s = record(path)
        if not s["spec"].get("review") or not s["turns"]:
            raise ValueError("campaign has no pending review")
        item = s["turns"][-1].get("action",{})
        if item.get("patch",{}).get("sha256") != patch_sha256:
            raise ValueError("review hash does not match current patch")
        checked(item["patch"])
        if s["status"] == "awaiting_review":
            item["approved_sha256"] = patch_sha256
            s["status"] = "ready"
            save(path,s)
    return resume(task_id)

def summary(s):
    return {k:s[k] for k in ("id","task","status","baseline","best","used","pending")} | {
        "reason":s.get("reason"),"turns":len(s["turns"]),
        "hardware_snapshot":s.get("spec", {}).get("hardware_snapshot"),
        "target_speedup":s.get("spec", {}).get("target_speedup"),
        "active_stage":s.get("spec", {}).get("active_stage"),
        "shape_spec":s.get("spec", {}).get("shape_spec"),
        "incumbent_id":s.get("lineage", {}).get("incumbent_id", s.get("best")),
        "inheritance":s.get("lineage"),
        "trajectory":str(location(s["id"])/"campaign.json")}


def transition(task_id):
    """Advance an opt-in campaign while preserving its accepted incumbent."""

    path = location(task_id) / "campaign.json"
    with device_slot(path.parent / ".lock"):
        state = record(path)
        advance_stage(state)
        save(path, state)
    return state

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="cmd",required=True)
    new = commands.add_parser("start")
    new.add_argument("id")
    new.add_argument("--config", type=Path, default=CONFIG)
    new.add_argument("--baseline")
    new.add_argument("--profile")
    new.add_argument("--comparison-profile", help="freeze a same-input historical Profile against the initial Profile")
    new.add_argument("--session")
    new.add_argument("--mode",choices=["F0","F1","F2","F3"],default="F3")
    new.add_argument("--focus",default="")
    new.add_argument("--history-record", help="reuse a registered measured regression on matching calls")
    new.add_argument("--history-feedback", action="store_true", help="include the frozen negative observation in the model request")
    new.add_argument("--target-shape", help="require a device graph change only at this registered shape and pair it")
    new.add_argument("--library-feedback", action="store_true", help="include same-card, same-shape library comparisons")
    new.add_argument("--hardware-snapshot", help="freeze a validated BW1000 hardware.json for model context")
    new.add_argument("--target-speedup", type=float, default=None,
                     help="strict per-shape complete-call target relative to the bound parent")
    new.add_argument("--shape-spec", dest="shape_spec_version",
                     choices=[SHAPE_SPEC_VERSION, PAIRED_AGENT_SHAPE_SPEC_VERSION],
                     help="bind a registered development or paired-agent shape registry")
    new.add_argument("--stage", choices=list(STAGES), default="algorithm_structure",
                     help="active EGG-inspired optimization stage")
    new.add_argument("--continuous-inheritance", action="store_true",
                     help="make every new patch inherit the currently confirmed winner")
    new.add_argument("--strategy-space", action="store_true",
                     help="bind the finite operator strategy menu and robust cost model")
    new.add_argument("--operator-skill", action="store_true", help="include the task-specific BW1000 optimization guidance")
    repair = new.add_mutually_exclusive_group()
    repair.add_argument("--repair-feedback", action="store_true", help="use version 1 repair diagnostics")
    repair.add_argument("--repair-feedback-v2", dest="repair_feedback", action="store_const", const="v2",
                        help="bind cited evidence automatically and explain compiler and edit failures")
    new.add_argument("--lifecycle-feedback",action="store_true")
    new.add_argument("--repair-first",action="store_true",help="after a diagnosed failure, repair that source or stop")
    new.add_argument("--review",action="store_true")
    for key in LIMITS:
        new.add_argument("--profile-budget" if key == "profile" else "--"+key, dest="limit_"+key, type=int,default=LIMITS[key])
    review = commands.add_parser("approve")
    review.add_argument("id")
    review.add_argument("sha256")
    for command in ("show","resume","handoff","advance-stage"):
        commands.add_parser(command).add_argument("id")
    args = cli.parse_args()
    if args.cmd == "start":
        start(args.id,baseline=args.baseline,profile=args.profile,comparison_profile=args.comparison_profile,session=args.session,mode=args.mode,
              focus=args.focus,target_shape=args.target_shape,history_record=args.history_record,history_feedback=args.history_feedback,library_feedback=args.library_feedback,operator_skill=args.operator_skill,repair_feedback=args.repair_feedback,repair_first=args.repair_first,review=args.review,config_path=args.config,lifecycle_feedback=args.lifecycle_feedback,hardware_snapshot=args.hardware_snapshot,target_speedup=args.target_speedup,shape_spec_version=args.shape_spec_version,stage=args.stage,continuous_inheritance=args.continuous_inheritance,strategy_space=args.strategy_space,limits={k:getattr(args,"limit_"+k) for k in LIMITS})
    if args.cmd == "handoff":
        print(json.dumps(inheritance_handoff(record(location(args.id)/"campaign.json")),ensure_ascii=False))
        return
    if args.cmd == "advance-stage":
        print(json.dumps(summary(transition(args.id)),ensure_ascii=False))
        return
    s = record(location(args.id)/"campaign.json") if args.cmd == "show" else (approve(args.id,args.sha256) if args.cmd=="approve" else resume(args.id))
    print(json.dumps(summary(s),ensure_ascii=False))

if __name__ == "__main__":
    main()
