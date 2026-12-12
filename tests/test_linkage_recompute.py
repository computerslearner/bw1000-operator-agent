import copy
import unittest

from analysis.linkage_recompute import calibration, measured


def observation(left=20., right=10.):
    values = {'reference': [left] * 15, 'candidate': [right] * 15}
    raw = {'samples': [{'implementation': arm, 'metric': 'wall_group_mean_us', 'elapsed_us': v}
                       for arm, rows in values.items() for v in rows]}
    for arm in values:
        raw[arm] = {'wall_group_mean_us': {'samples_us': values[arm], 'median_us': values[arm][0]}}
    return {'raw': raw, 'ratio': left / right}


class IndependentRecompute(unittest.TestCase):
    def test_recomputes_direct_pair(self):
        self.assertEqual(measured(observation()), (2., True))

    def test_rejects_stored_ratio_tampering(self):
        p = observation(); p['ratio'] = 3.
        with self.assertRaises(ValueError):
            measured(p)

    def test_rejects_incomplete_raw_samples(self):
        p = observation(); p['raw']['samples'].pop()
        with self.assertRaises(ValueError):
            measured(p)

    def test_rejects_modified_median(self):
        p = observation(); p['raw']['candidate']['wall_group_mean_us']['median_us'] = 1.
        with self.assertRaises(ValueError):
            measured(p)

    def test_calibrates_from_raw_self_controls(self):
        gain, stable = calibration({'controls': [observation(10., 10.), observation(10.1, 10.)]})
        self.assertAlmostEqual(gain, .03)
        self.assertTrue(stable)


if __name__ == '__main__':
    unittest.main()
