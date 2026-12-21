"""V3 invariants. No model, device, or mutable experiment is required."""

import tempfile
import unittest
from pathlib import Path

from agent.v3_model import accepted_choices, freeze
from optimization.candidates import CandidateStore
from optimization.v3_delivery import alternatives, dispatch
from optimization.v3_measure import classify, compare, pair, register
from optimization.v3_policy import offered, selected
from optimization.v3_space import ROWS, family, geometry, options, sha, source
from runner.process import save

TASK = "layernorm_compat_v1"
SID = "M02"
START = ["centered_128", "base"]


class Design(unittest.TestCase):
    def test_malformed_choices_are_not_executable(self):
        choices = {"x": {"ok": ""}}
        for obj in ([], None, {"x": []}, {"x": "unknown"}, {"x": {}}):
            self.assertEqual(accepted_choices(obj, choices), {"x": None})
        self.assertEqual(accepted_choices({"x": "ok"}, choices), {"x": "ok"})

    def test_menu(self):
        total = 0
        for t, rows in ROWS.items():
            self.assertEqual(len(rows), 10)
            for sid, r in rows.items():
                plans = options(t, sid)
                self.assertEqual(len(set(plans)), len(plans))
                for p in plans:
                    layout = geometry(t, sid, p)
                    self.assertGreater(min(layout["grid"]), 0)
                    self.assertLessEqual(layout["threads"], 1024)
                    mod = source(t, sid, p)
                    self.assertIn("if axes != " + repr(tuple(r["values"])), mod)
                    self.assertNotIn('os.environ.get("HLK_', mod)
                    total += 1
        self.assertEqual(total, 615)

    def test_refuse_unavailable_program(self):
        for p in ['open("bad")', "mmac_4096_64_16", "centered_0"]:
            with self.assertRaises(ValueError):
                source(TASK, SID, p)

    def test_failed_first_reopens_without_changing_parent(self):
        for status in ["compile_failed", "loss", "flat", "unstable", "same_hip", "invalid_choice"]:
            failed = [
                dict(
                    trial=["reread_64", "attempt"] if status != "invalid_choice" else None,
                    result={"outcome": status},
                )
            ]
            state, choices = offered(TASK, SID, START, failed, "adaptive", 80)
            self.assertEqual(state, "reopen")
            self.assertNotIn(START[0], choices)
            self.assertIn("reread", map(family, choices))
            if failed[0]["trial"]:
                self.assertNotIn("reread_64", choices)
            self.assertEqual(selected(START, failed), START)
            mode, strict = offered(TASK, SID, START, failed, "strict", 80)
            self.assertEqual(mode, "locked")
            self.assertEqual(set(map(family, strict)), {"centered"})

    def test_inherit_only_winner(self):
        win = ["reread_64", "child"]
        steps = [dict(trial=win, result={"outcome": "confirmed"})]
        state, choices = offered(TASK, SID, START, steps, "adaptive", 80)
        self.assertEqual(state, "inherit")
        self.assertEqual(set(map(family, choices)), {"reread"})
        steps.append(dict(trial=["reread_128", "other"], result={"outcome": "flat"}))
        self.assertEqual(selected(START, steps), win)
        self.assertEqual(alternatives(START, {"adaptive": steps})["first"], win)

    def test_fixed_order_and_exhaustion(self):
        t = "reduce_sum_v1"
        state, choices = offered(t, SID, ["row_128", "base"], [], "fixed", 80)
        self.assertEqual(list(choices), ["tiled_128_256"])
        attempts = [dict(trial=[p, "id"], result={"outcome": "loss"}) for p in options(TASK, SID)]
        self.assertFalse(offered(TASK, SID, START, attempts, "adaptive", 80)[1])

    def test_dedup_by_program_with_distinct_ancestors(self):
        job = {}
        for id_ in ["a", "b"]:
            pair(job, TASK, SID, START, ["centered_64", id_])
        self.assertEqual(len(job[TASK][SID]["pairs"]), 1)
        self.assertEqual(job[TASK][SID]["candidates"]["centered_64"], "a")

    def test_noise_and_confirmation(self):
        for ratios, noise, out in [
            ([1.04] * 3, 0, "confirmed"),
            ([1.02] * 3, 0, "flat"),
            ([0.9] * 3, 0.1, "loss"),
            ([1.5] * 3, 0.12, "unstable"),
            ([1, 1.2, 1.2], 0, "unstable"),
        ]:
            self.assertEqual(classify([1, 1], ratios, noise)["outcome"], out)
        self.assertEqual(classify([0.96, 1], [1.1] * 3, 0)["outcome"], "flat")
        self.assertEqual(classify([0.8, 1], [2] * 3, 0)["outcome"], "unstable")
        self.assertEqual(compare(None, None, None, None, "a", "a")["outcome"], "same")

    def test_freeze_rejects_rewrites(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "contract.json"
            freeze(path, {"a": 1})
            with self.assertRaises(ValueError):
                freeze(path, {"a": 2})

    def test_child_is_bound_to_parent_and_dispatch(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            parent = register(root, TASK, SID, START[0])
            child = register(root, TASK, SID, "reread_64", parent)
            self.assertEqual(register(root, TASK, SID, "reread_64", parent), child)
            freeze(root / "release.json", {TASK: {SID: ["reread_64", child]}})
            s, p, candidate = dispatch(root, TASK, ROWS[TASK][SID]["values"])
            self.assertEqual(candidate.manifest["parent_id"], parent)
            self.assertEqual((s, p), (SID, "reread_64"))
            with self.assertRaises(ValueError):
                dispatch(root, TASK, [17, 33])
            with self.assertRaises(ValueError):
                CandidateStore(root / "candidates").load(child, task_key=TASK, task_hash="changed")
            (candidate.directory / "source/kernel.py").write_text("raise RuntimeError()")
            with self.assertRaises(ValueError):
                dispatch(root, TASK, ROWS[TASK][SID]["values"])

    def test_raw_pair_replay_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for i in range(3):
                base = root / "stages" / "s" / f"w{i}" / TASK / SID
                base.mkdir(parents=True)
                timings = {}
                for k in ["a-aa0", "a-aa1", "a--b"] if i == 0 else ["a--b"]:
                    samples = [
                        dict(implementation=name, metric="wall_group_mean_us", elapsed_us=us)
                        for name, us in [("reference", 2), ("candidate", 1 if k == "a--b" else 2)]
                        for _ in range(15)
                    ]
                    path = base / (k + ".json")
                    save(path, dict(samples=samples))
                    timings[k] = {"digest": sha(path.read_bytes())}
                save(
                    base / "result.json",
                    dict(
                        inputs={},
                        implementations={p: dict(status="valid", hip=p, source=p) for p in "ab"},
                        timings=timings,
                    ),
                )
            self.assertEqual(compare(root, "s", TASK, SID, "a", "b")["outcome"], "confirmed")
            path.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                compare(root, "s", TASK, SID, "a", "b")
