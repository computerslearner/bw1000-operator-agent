"""Compare explicit FP32 accumulation orders on public, hash-bound failure coordinates."""
import numpy as np

from runner.observation import digest


def order_probe(products, formal):
    products = np.asarray(products, dtype=np.float32)
    if products.ndim != 1 or not products.size or not np.isfinite(products).all():
        return None
    sequential = np.add.accumulate(products, dtype=np.float32)[-1]
    starts = range(0, len(products), 16)
    partials = [np.add.accumulate(products[i:i + 16], dtype=np.float32)[-1] for i in starts]
    grouped = np.add.accumulate(partials, dtype=np.float32)[-1]
    modes = {"forward_k": sequential, "groups_of_16_then_forward": grouped}
    if not all(np.isfinite(value) and abs(float(value)) < 65520 for value in modes.values()):
        return None
    return {mode: {"product_fp32":float(value), "rounded_fp16":float(np.float16(value)),
                   "matches_formal_fp32":float(value) == formal}
            for mode, value in modes.items()}


def public_order_probes(state, failures):
    from pathlib import Path
    import torch
    from agent.generation_flow import bound, read
    from runner.contract import ROOT
    evaluation = read(bound({"path":state["evaluation"], "sha256":state["evaluation_sha256"]}))
    if evaluation.get("source_candidate_id") != state["candidate"] or evaluation.get("task_key") != state["task"]:
        raise ValueError("public accumulation probe evaluation binding mismatch")
    cases = evaluation.get("inputs", {}).get("cases", {})
    public_rows = evaluation.get("correctness", {}).get("cases", [])
    results = []
    for row in failures[:3]:
        if row not in public_rows or row.get("status") != "numeric_fail":
            continue
        point = row.get("first_violation") or {}
        stages = point.get("reference_stages") or {}
        record = cases.get(row.get("case_id"), {})
        if not record.get("file") or not stages or point.get("position") != stages.get("position"):
            continue
        path = Path(record["file"]).resolve()
        if not path.is_relative_to(ROOT / "results/inputs") or not path.is_file() or path.stat().st_size > 64*1024**2:
            continue
        if digest(path) != record["file_sha256"]:
            raise ValueError("public accumulation probe input digest changed")
        tensors = torch.load(path, map_location="cpu", weights_only=True)
        i, j = point["position"]
        left = tensors["a"][i].numpy().astype(np.float32)
        right = tensors["b"][:, j].numpy().astype(np.float32)
        values = order_probe(left * right, stages["P_fp32"])
        if values:
            results.append({"case_id":row["case_id"], "position":point["position"],
                            "formal_fp32_product":stages["P_fp32"], "formal_fp16_product":stages["C_fp16"],
                            "cpu_order_probes":values})
    return results
