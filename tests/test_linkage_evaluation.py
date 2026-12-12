"""CPU controls for missing/unstable observations and immutable replay decisions."""
import tempfile
from pathlib import Path
import unittest

from optimization.linkage_evaluation import freeze, geometric, needs_recheck, read, verdict


class LinkageControls(unittest.TestCase):
    def test_no_partial_collection_gm(self):
        self.assertIsNone(geometric([2., None, 2.]))
        self.assertIsNone(geometric([]))
        self.assertIsNone(geometric([1., float('nan')]))
        self.assertAlmostEqual(geometric([.5, 2.]), 1.)

    def test_requires_three_stable_processes(self):
        self.assertEqual(verdict([2.] * 3, [.03] * 3, [True, False, True]), 'unconfirmed')
        self.assertEqual(verdict([2.] * 2, [.03] * 2, [True] * 2), 'unconfirmed')

    def test_noise_threshold_and_sign(self):
        self.assertEqual(verdict([1.02] * 3, [.03] * 3, [True] * 3), 'tie')
        self.assertEqual(verdict([1.2] * 3, [.03] * 3, [True] * 3), 'win')
        self.assertEqual(verdict([.8] * 3, [.03] * 3, [True] * 3), 'loss')
        self.assertEqual(verdict([1.2, .8, 1.], [.03] * 3, [True] * 3), 'mixed')
        self.assertEqual(verdict([1.2] * 3, [.3] * 3, [True] * 3), 'tie')

    def test_identity_cannot_gain_from_noise(self):
        self.assertEqual(verdict([1.9] * 3, [.03] * 3, [True] * 3, identical=True), 'identity_1.0')

    def test_freeze_preserves_original(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'receipt.json'
            freeze(path, {'value': 1})
            original = path.read_bytes()
            freeze(path, {'value': 1})
            with self.assertRaises(ValueError):
                freeze(path, {'value': 2})
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(read(path), {'value': 1})

    def test_recheck_trigger_independent_of_gain_sign(self):
        def row(ratio, stable=True):
            return {'status': 'completed', 'rows': {'D01': {'calibration': {'parent': {'stable': stable}},
                'comparisons': {'parent_final': {'ratio': ratio, 'stable': stable, 'status': 'measured'}}}}}
        self.assertFalse(needs_recheck([row(1.2)] * 3))
        self.assertFalse(needs_recheck([row(.8)] * 3))
        self.assertTrue(needs_recheck([row(1.2), row(1.2, False), row(1.2)]))
        self.assertTrue(needs_recheck([row(1.), row(1.2), row(1.)]))


if __name__ == '__main__':
    unittest.main()
