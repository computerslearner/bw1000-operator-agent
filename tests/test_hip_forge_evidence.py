"""Independent replays must detect altered raw observations."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from agent.hip_forge_generation import save
from analysis.hip_forge_evidence import device, timing_row
from runner.timing import benchmark_weekly_pair


class Evidence(unittest.TestCase):
    def test_full_call_medians_and_sequence(self):
        event = Mock()
        event.elapsed_time.return_value = .01
        clock = iter(range(0, 100000000, 100000))
        row = benchmark_weekly_pair(lambda: None, lambda: None, synchronize=lambda: None,
                                    event_factory=lambda: event, clock_ns=lambda: next(clock))
        timing_row(row)
        for change in (lambda d: d["samples"].pop(), lambda d: d["schedule"].reverse(),
                       lambda d: d["samples"][101].update(group_total_us=1),
                       lambda d: d["candidate"]["wall_group_mean_us"].update(median_us=5),
                       lambda d: d.update(wall_speedup=50), lambda d: d.update(scheduling_seed=18)):
            copy = deepcopy(row)
            change(copy)
            with self.assertRaises(ValueError):
                timing_row(copy)

    def test_device_observation(self):
        cards = [{"runtime_index": i, "pci_bus_id": str(i), "samples": [
            dict(unix_time=t, gpu_busy_percent=0, vram_total_bytes=64 << 30, vram_used_bytes=1)
            for t in range(5)]} for i in range(8)]
        placement = dict(pci="4", card=4)
        record = dict(status="selected", observations=cards, selected=cards[4],
                      policy=dict(max_gpu_busy_percent=10, min_free_gib=40, preferred_card=4))
        with TemporaryDirectory() as root:
            p = Path(root)
            save(p / "pass", record)
            self.assertEqual(len(device(p / "pass", placement)), 64)
            for i, edit in enumerate((lambda c: c[1]["samples"].pop(),
                                      lambda c: c[4]["samples"][2].update(gpu_busy_percent=12),
                                      lambda c: c[4]["samples"][1].update(vram_used_bytes=30 << 30),
                                      lambda c: c[7].update(pci_bus_id="4"))):
                copy = deepcopy(record)
                edit(copy["observations"])
                f = p / str(i)
                save(f, copy)
                with self.assertRaises(ValueError):
                    device(f, placement)
