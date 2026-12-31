"""Offline checks for the thesis tree and its archived BW1000 observations."""
import csv
import hashlib
import json
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "流程/实施证据/bw1000-01"
REPLAY = ROOT / ".agents/skills/bw1000-operator-profile/scripts/replay.py"
FIGURES = ROOT / "流程/md/汇报图像/基础工作与阶段进展/draw_figures.py"


class WorkspaceTests(unittest.TestCase):
    def test_no_runtime_dependency_on_retired_directories(self):
        for name in ("学习", "examples/add_relu_fp32"):
            path = ROOT / name
            self.assertFalse(path.exists() or path.is_symlink(), f"Retired directory restored: {name}")
        directories = ("agent", "analysis", "configs", "env", "kernels", "optimization",
                       "runner", "scripts", "schemas", "tasks", ".agents/skills", "tests")
        bad = []
        for directory in directories:
            for path in (ROOT / directory).rglob("*"):
                if path.suffix not in {".py", ".sh", ".ps1", ".json", ".yaml", ".yml", ".toml", ".hip", ".cpp"}:
                    continue
                if path == Path(__file__).resolve() or "local" in path.relative_to(ROOT).parts:
                    continue
                text = path.read_text(encoding="utf-8-sig").replace("\\", "/")
                if any(token in text for token in ("学习/", "算子优化与Agent实训", "examples/add_relu_fp32")):
                    bad.append(path.relative_to(ROOT))
        self.assertEqual([], bad)

    def test_report_uses_exactly_three_distinct_windows_per_shape(self):
        read_windows = runpy.run_path(str(FIGURES))["paired_windows"]
        for folder, stage, ratio in (("reduce", "label", "ratio"), ("reduce/round2", "stage", "speedup")):
            source = EVIDENCE / folder / "paired-summary.csv"
            data = read_windows(source, stage, ratio)
            self.assertEqual({k: len(v) for k, v in data.items()}, {"R05": 3, "R06": 3, "R07": 3})
            with TemporaryDirectory() as tmp:
                broken = Path(tmp) / source.name
                lines = source.read_text(encoding="utf-8-sig").splitlines()
                for rows in (lines[:-1], lines + [lines[1]]):
                    broken.write_text("\n".join(rows), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        read_windows(broken, stage, ratio)
                rows = list(csv.reader(lines))
                for value in ("nan", "inf", "0", "-1"):
                    rows[1][rows[0].index(ratio)] = value
                    with broken.open("w", newline="", encoding="utf-8") as handle:
                        csv.writer(handle).writerows(rows)
                    with self.assertRaises(ValueError):
                        read_windows(broken, stage, ratio)

    def test_profile_checks_evidence_location_and_bytes(self):
        verify = runpy.run_path(str(REPLAY))["verified"]
        config = EVIDENCE / "reduce/R04/experiment.json"
        digest = hashlib.sha256(config.read_bytes()).hexdigest()
        ref = {"path": str(config.relative_to(ROOT)), "sha256": digest}
        self.assertEqual(verify(ref), config)
        with self.assertRaisesRegex(ValueError, "changed"):
            verify({**ref, "sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "current project"):
            verify({**ref, "path": "../foreign.json"})

    def test_profile_rejects_invalid_measurements(self):
        classify = runpy.run_path(str(REPLAY))["classify"]
        for speed, expected in ((1.05, "gain"), (1.0, "tie"), (0.94, "regression")):
            self.assertEqual(classify(speed, 0.03, 0.1, 0.1), expected)
        self.assertEqual(classify(1.05, 0.03, 0.11, 0.1), "unstable")
        for speed, spread in ((float("nan"), 0), (float("inf"), 0), (0, 0), (1, float("nan")), (1, -1)):
            with self.assertRaises(ValueError):
                classify(speed, 0.03, spread, 0.1)

    def test_profile_replay_never_switches_to_another_card(self):
        replay = runpy.run_path(str(REPLAY))
        select = replay["select_registered_device"]
        config = json.loads((EVIDENCE / "reduce/R04/experiment.json").read_bytes())
        self.assertEqual(config["version"], replay["VERSION"])
        self.assertEqual((config["task_key"], config["shape_id"]), ("op02_f32_weekly_v2", "R04"))
        devices = json.loads((ROOT / "env/device_mapping.json").read_bytes())["devices"]
        rows = [{**d, "samples": [{"vram_total_bytes": 64 << 30, "vram_used_bytes": 0,
                                  "gpu_busy_percent": 0} for _ in range(5)]} for d in devices]
        self.assertEqual(select(rows, config["pci"])["runtime_index"], 7)
        with self.assertRaises(PermissionError):
            select(rows, rows[0]["pci_bus_id"])
        rows[7]["samples"][0]["gpu_busy_percent"] = 11
        with self.assertRaises(RuntimeError):
            select(rows, config["pci"])
        rows[7]["samples"][0]["gpu_busy_percent"] = 10
        rows[7]["samples"][2]["vram_used_bytes"] = 24 << 30
        self.assertEqual(select(rows, config["pci"])["runtime_index"], 7)
        rows[7]["samples"][2]["vram_used_bytes"] = 25 << 30
        with self.assertRaises(RuntimeError):
            select(rows, config["pci"])
        rows[7]["samples"].pop()
        with self.assertRaises(ValueError):
            select(rows, config["pci"])


if __name__ == "__main__":
    unittest.main()
