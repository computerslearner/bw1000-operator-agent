import ast
import unittest

from agent.reduce_budget import (LIMIT, SOURCES, inherited_choices, recoverable_shapes,
                                 require_baseline_gain, validate_plan)
from analysis.reduce_resources import FIELDS, parse_notes
from agent.source_scoring import receipt
from runner.contract import ROOT
from agent.reduce_holdout import select
from agent.reduce_search import validate_graph, shape_facts
from optimization.reduce_variants import MENU, WIDE, specialize_wide


class WideSearchTests(unittest.TestCase):
    def test_baseline_veto_only_changes_provisional_gains(self):
        states = ["gain", "flat", "loss", "unstable", "gain"]
        first = {"shapes": {i: {"status": value} for i, value in enumerate(states)}}
        second = {"shapes": {0: {"status": "flat"}, 4: {"status": "gain"}}}
        require_baseline_gain(first, second)
        self.assertEqual([r["status"] for r in first["shapes"].values()],
                         ["unconfirmed", "flat", "loss", "unstable", "gain"])

    def test_kernel_metadata_binding(self):
        fields = "".join(f"    .{key}: {i}\n" for i, key in enumerate(FIELDS))
        note = "amdhsa.kernels:\n  - .args:\n    .name: sum\n" + fields
        target = "amdhsa.target: 'amdgcn-amd-amdhsa--gfx936:sramecc+'\n"
        self.assertEqual(parse_notes(note + target, "sum", "gfx936")["sgpr_count"], 1)
        for invalid in (note + note + target, note + target.replace("936", "900"),
                        note.replace(".name: sum", ".name: other") + target,
                        note.replace(".sgpr_count:", ".unknown:") + target):
            with self.assertRaises(ValueError):
                parse_notes(invalid, "sum", "gfx936")

    def test_inherit_all_confirmed_branches(self):
        choices = {"M03":[2,128], "L03":[2,128]}
        changes = {"choices":choices, "candidate":"best"}
        winner = {"candidate":"best", "decisions":{"shapes":{k:{"status":"gain"} for k in choices}}}
        self.assertEqual(inherited_choices(changes, winner), choices)
        for change in (dict(choices={"L03":[2,128]}), dict(candidate="unrelated")):
            with self.assertRaises(ValueError):
                inherited_choices({**changes, **change}, winner)
        winner["decisions"]["shapes"]["M03"]["status"] = "flat"
        with self.assertRaises(ValueError):
            inherited_choices(changes, winner)

    def test_dual_target_does_not_use_cumulative_gap(self):
        base = dict(device={"name": "BW1000"}, source_candidate_id="g")
        row = dict(shape_id="L01", shape=[512, 4096],
                   candidate={"wall_group_mean_us":{"median_us":12}},
                   reference={"wall_group_mean_us":{"median_us":9}})
        profile = dict(**base, shape_id="L01", shape=row["shape"],
                       observations=[dict(name="inter_kernel_gap_us", value=216)])
        for mode in ("ctypes", "hip-prepared-single-v1"):
            if mode != "ctypes":
                base["launch_binding"] = {"backend":mode}
            data = shape_facts(base, row, profile, {"sha256":"hash"})
            self.assertEqual(data["launcher"], mode)
            self.assertEqual(data["dual_target_us"], 6)
            self.assertEqual(data["required_logical_GBps"], 699.39)
            self.assertNotIn("inter_kernel_gap_us", data["observations"])
        with self.assertRaises(ValueError):
            shape_facts(base, row, dict(profile, shape_id="L02"), {"sha256":"hash"})

    def test_plan_locks_validation_and_retry_limit(self):
        plan = dict(version=3, order=list(MENU), budget=LIMIT, repair_per_proposal=1,
                    menu={k: list(v) for k, v in MENU.items()},
                    sources=[receipt(ROOT / path) for path in SOURCES])
        validate_plan(plan)
        for change in (dict(repair_per_proposal=2), dict(sources=plan["sources"][:-1]),
                       dict(version=2), dict(order=list(reversed(MENU)))):
            with self.assertRaises(ValueError):
                validate_plan({**plan, **change})

    def test_budget_does_not_exhaust_menu(self):
        self.assertEqual(LIMIT, 3)
        self.assertGreater(len(MENU), LIMIT)
        self.assertEqual(len({axis for axis, _, _ in MENU.values()}), 4)

    def test_static_dispatch_guards(self):
        scaffold = "def _make_kernel(M,N,block,threads):\n    num_tiles = _ceil_div(N, tile_width)\n"
        for choice in MENU:
            code = specialize_wide(scaffold, {"L01":choice, "L02":choice})
            ast.parse(code)
            self.assertEqual(code.count("block == 256 and threads == 128"), 2)
            self.assertNotIn("(2048, 8192)", code)
            self.assertIn("(512, 4096)", code)
        for invalid in ({}, {"M04":"dual"}, {"L01":"unknown"}):
            with self.assertRaises(ValueError):
                specialize_wide(scaffold, invalid)

    def test_recovery_only_after_complete_main_checks(self):
        main = {"status":"provisional_pass", "correctness":{"cases":[{}]*26}}
        report = {"checks":[{"passed":True, "shape":"512x4096"} for _ in range(170)]}
        self.assertEqual(recoverable_shapes(main, report), [])
        report["checks"][0] = {"passed":False, "shape":"2048x8192"}
        self.assertEqual(recoverable_shapes(main, report), ["L01","L02"])
        self.assertEqual(recoverable_shapes(dict(main, status="failed"), report), [])
        report["checks"][1] = {"passed":False, "shape":"4096x1024"}
        self.assertEqual(recoverable_shapes(main, report), [])

    def test_inherited_graph_is_locked(self):
        before = {"4096x1024":{}, "2048x4096":{}}
        after = {**before,"2048x4096":{"graph":{"calls":[{"grid":[2048,1,1],"block":[256,1,1]}]}}}
        validate_graph(before, after, {}, {"L02":"wave4"})
        with self.assertRaises(ValueError):
            validate_graph(before, after, {}, {"L02":"wave1"})
        after["4096x1024"] = {"unintended":True}
        with self.assertRaises(ValueError):
            validate_graph(before, after, {}, {"L02":"wave4"})

    def test_never_promote_reverted_branch(self):
        result = {"pool":{"g0":"prior","best":dict.fromkeys(WIDE, "prior")},
                  "history":[{"choice":"dual","candidate":"c","status":"measured",
                              "shapes":{"L02":{"status":"gain"}},"rollback":["L04"]}]}
        self.assertEqual(select(result, "prior"), {})
        result["pool"]["best"]["L02"] = "c"
        self.assertEqual(select(result,"prior"), {"L02":"dual"})
        result["pool"]["best"]["L04"] = "c"
        with self.assertRaises(ValueError):
            select(result,"prior")
