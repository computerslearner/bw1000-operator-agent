"""Device-switch regressions: retain strict single-card PCI identity checking."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from runner import device, environment


class DeviceMappingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root/'env').mkdir()
        (self.root/'env/device_mapping.json').write_text(json.dumps({
            'assigned_runtime_index': 5, 'assigned_pci_bus_id': '0000:b8:00.0'}))
        for module in (device, environment):
            replacement = patch.object(module, 'ROOT', self.root)
            replacement.start()
            self.addCleanup(replacement.stop)

    def verify(self, pci, count=1):
        query = Mock(side_effect=lambda bus, size, index: setattr(bus, 'value', pci.encode()) or 0)
        lib = Mock(hipDeviceGetPCIBusId=query)
        with patch.object(device.ctypes, 'CDLL', return_value=lib), \
             patch.object(device.torch.cuda, 'device_count', return_value=count), \
             patch.object(device.torch.cuda, 'get_device_name', return_value='BW1000_H'):
            return device.verify_assigned_device()

    def test_selected_hcu5_is_accepted(self):
        self.assertEqual(self.verify('0000:b8:00.0')['pci_bus_id'], '0000:b8:00.0')

    def test_old_hcu1_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self.verify('0000:2b:00.0')

    def test_multiple_visible_devices_are_rejected(self):
        with self.assertRaises(RuntimeError):
            self.verify('0000:b8:00.0', count=2)

    def test_snapshot_follows_selected_hardware_index(self):
        result = Mock(stdout='{"card5": {"HCU use (%)": "0.0"}}')
        with patch.object(environment.subprocess, 'run', return_value=result) as run:
            snapshot = environment.device_snapshot()
        self.assertEqual(run.call_args.args[0][1:3], ['-d', '5'])
        self.assertEqual(snapshot['pci_bus_id'], '0000:b8:00.0')
        self.assertIn('card5', snapshot['data'])

    def test_load_window_rejects_unassigned_pci(self):
        with self.assertRaises(ValueError):
            environment.pci_load_window('0000:2b:00.0')


if __name__ == '__main__':
    unittest.main()
