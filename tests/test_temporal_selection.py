"""Regression tests for pulse selection through the standard fit and native export."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from burstsurveyor.science.fit import export_event, fit_event, load_event
from burstsurveyor.science.model import pulse, scattered_edge
from burstsurveyor.science.temporal_selection import _peak_bins


def observation(directory, arrivals, seed):
    t = np.arange(96)
    band = np.linspace(-1, 1, 32)
    y = np.random.default_rng(seed).normal(0, .8, (len(band), len(t)))
    for j, arrival in enumerate(arrivals):
        spectrum = 1 + .45*np.cos(6*band + 2*j)
        y += 3*spectrum[:, None]*np.exp(-.5*((t-arrival)/(2.5+j))**2)
    path = Path(directory) / "observation.npz"
    grid = dict(res_time=.001, res_freq=12.5, freqs_bin0=400., times_bin0=0., is_dedispersed=True)
    np.savez(path, data_full=y.astype("float32"), metadata=json.dumps(grid))
    return path


class TemporalSelectionTests(unittest.TestCase):
    def test_scattered_peak_matches_the_native_bin_maximum(self):
        bins = np.arange(-20, 140)
        for sigma, tau in [(.15, .02), (.55, 14.), (2.3, 8.), (13., .04), (4., 34.)]:
            for t0 in [-1.4, 37.25, 46.7]:
                with self.subTest(sigma=sigma, tau=tau, t0=t0):
                    row = dict(n=1, scatter=True, x=[0., t0, np.log(sigma), 0., 0., 0., np.log(tau)])
                    edges = np.arange(bins[0]-.5, bins[-1]+1.) - t0
                    reference = np.diff(scattered_edge(edges, sigma, tau)[0])
                    self.assertEqual(_peak_bins(row)[0], bins[np.argmax(reference)])

    def test_default_refits_one_temporal_component_per_injected_pulse(self):
        for arrivals, seed in [([36.], 1), ([36., 63.], 10)]:
            with self.subTest(arrivals=arrivals), TemporaryDirectory() as folder:
                path = observation(folder, arrivals, seed)
                fit = fit_event(path, folder)
                review = fit["bounded_review"]["temporal_selection"]
                self.assertGreater(review["initial_count"], len(arrivals))
                self.assertEqual(review["status"], "reduced")
                self.assertEqual(review["trials"][-1]["reason"], "selected")
                native = export_event(path, fit, Path(folder) / "fit.npz", folder)
                self.assertEqual(native["status"], "provisional")
                self.assertTrue(native["temporal_guard"]["coverage"]["passed"])
                self.assertTrue(native["temporal_guard"]["residual"]["passed"])
                self.assertEqual(native["selected"]["n"], len(arrivals))
                measured = np.asarray(native["fitburst_parameters"]["arrival_time"])*1000
                np.testing.assert_allclose(measured, arrivals, atol=.5)

    def test_native_rejection_publishes_only_the_parent_and_retries_identically(self):
        with TemporaryDirectory() as folder:
            path = observation(folder, [36.], 1)
            fit = fit_event(path, folder)
            parent = fit["bounded_review"]["temporal_selection"]["parent"]
            out = Path(folder) / "fit.npz"
            with patch("burstsurveyor.science.pulse_coverage.assess_pixels", return_value={"passed": False}):
                native = export_event(path, fit, out, folder)
                again = export_event(path, fit, out, folder)
            self.assertEqual(native["status"], "provisional")
            self.assertEqual(native["prediction_sha256"], again["prediction_sha256"])
            self.assertEqual(native["selected"]["n"], parent["n"])
            self.assertEqual(native["rejected_reduction"]["count"], 1)
            data, _ = load_event(path, folder)
            row = native["selected"]
            expected = pulse(np.asarray(row["x"]), row["n"], row["scatter"], data.e.coords, data.indices, data.t)[0]
            with np.load(out) as pixels:
                np.testing.assert_allclose(pixels["prediction"][data.indices], expected, atol=2e-7, rtol=1e-6)
