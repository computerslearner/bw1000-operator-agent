"""Separate gfx936 name compatibility replay. Does not replace failed study turns."""
import argparse
from pathlib import Path

from agent.matrix_sweep import freeze, source
from agent.generation import read
from agent.study_search import apply
from agent.source_scoring import receipt, bound

if __package__:
    from . import raw_edit, raw_verify, raw_search
else:
    import raw_edit
    import raw_verify
    import raw_search


def replay(root):
    name = "tail-1"
    plan = read(root / "audit.json")
    t, _ = raw_verify.trial(root / "check", name, plan)
    reference = read(t.out / "verified.json")
    t.base = read(bound(reference["evaluation"]))
    t.state["spec"]["baseline"] = reference["evaluation"]
    t.state["candidates"][t.g0]["evaluation"] = reference["evaluation"]
    t.out = root / "compat" / name
    (t.out / "admissions").mkdir(parents=True, exist_ok=True)
    turn = root / "search" / name / "shared/1/turn.json"
    original = read(turn)
    builtin = "__builtin_hcu_mmac_f32_16x16x16_f16"
    if original["phase"] != "compile" or builtin not in original["error"]:
        raise ValueError("not the registered compiler failure")
    raw = source(t, t.g0)
    src = raw_edit.render(raw, t.dims[t.target], False, original["body"])
    before, core = src.split("def _raw_target(")
    if src != source(t, original["candidate"]) or core.count("            T.clear(") != 1:
        raise ValueError("failed to reproduce original proposal")
    definition = "#define " + builtin + " __builtin_amdgcn_mmac_f32_16x16x16f16\n"
    text = before + "def _raw_target(" + core.replace("            T.clear(", f"            T.import_source({definition!r})\n            T.clear(")
    cid = apply(t, t.g0, raw, text)
    freeze(t.out / "protocol.json", dict(candidate=cid, source=receipt(turn),
           code=receipt(Path(__file__)), model_calls=0, formal_performance_eligible=False))
    result = raw_search.evaluate(t, t.out, cid, {t.g0: reference["graphs"]}, [])
    freeze(t.out / "result.json", result)
    print(result["phase"], result.get("metrics"), result.get("error"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    replay(cli.parse_args().root.resolve())
