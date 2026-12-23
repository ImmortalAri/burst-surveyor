"""Channel splits shared by count selection and pulse-coverage checks."""

from types import SimpleNamespace
import unittest

import numpy as np

from burstsurveyor.science.pulse_coverage import _blocked, _folds, catalogue, residual_degradation


def observation():
    # Only the full band has at least eight usable channels. Two gaps exercise
    # the distinction between positions in a fold and native channel indices.
    raw = np.zeros((14, 64))
    event = SimpleNamespace(raw=raw, length=64, tiles=lambda ids: (ids,))
    return SimpleNamespace(e=event, indices=np.delete(np.arange(14), [3, 9]),
                           base=np.zeros(14), var=np.ones(14), noise_time=np.arange(64) < 16,
                           rho_channel=.5, rho_freq=0.)


class ChannelFoldTests(unittest.TestCase):
    def test_balanced_block_sizes_and_interleaving(self):
        for size in (*range(1, 257), 512, 1024, 4096, 16384):
            band = np.arange(size)
            left, right = _folds(band, True)
            self.assertLessEqual(abs(len(left) - len(right)), 1)
            np.testing.assert_array_equal(np.sort(np.r_[left, right]), band)
            if size >= 8:
                transitions = np.count_nonzero(np.diff(np.isin(band, left)))
                self.assertLessEqual(transitions, 2 * round(size / 8))
            else:
                np.testing.assert_array_equal(left, band[::2])
            even, odd = _folds(band, False)
            np.testing.assert_array_equal(even, band[::2])
            np.testing.assert_array_equal(odd, band[1::2])

    def test_masked_gaps_do_not_count_as_adjacent_pairs(self):
        data = observation()
        self.assertTrue(_blocked(data))
        data.indices = data.indices[::2]
        self.assertFalse(_blocked(data))

    def test_both_checks_require_replication_across_blocks(self):
        data = observation()
        raw = data.e.raw
        # This pulse is present in both parities but only one blocked fold.
        raw[[0, 1, 6, 7, 12, 13], 32] = 50.
        data.base = raw.mean(axis=1)
        omitted = np.zeros_like(raw)
        self.assertFalse(catalogue(data))
        self.assertTrue(residual_degradation(data, raw, omitted)["passed"])
        data.rho_channel = 0.
        self.assertTrue(catalogue(data))
        self.assertFalse(residual_degradation(data, raw, omitted)["passed"])

    def test_noise_floor_uses_larger_of_native_and_grouped_correlation(self):
        data = observation()
        data.e.raw[data.indices, 32] = 50.
        for data.rho_channel, data.rho_freq in ((0., 0.), (.5, .1), (.1, .5)):
            feature, = catalogue(data)
            rho = max(data.rho_channel, data.rho_freq)
            variance = (1 + rho) / (1 - rho) / len(data.indices) / feature["smooth_sigma"]
            self.assertAlmostEqual(feature["noise"], np.sqrt(variance))
