"""Regression tests for pulse selection through the standard fit and native export."""
import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import exponnorm

from burstsurveyor.science.fit import export_event, fit_event, load_event
from burstsurveyor.science.model import pulse
from burstsurveyor.science.temporal_selection import _blocked, _folds, _profile, _rank_geometry
from validation.stress import inject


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
    def test_scattering_must_beat_the_paired_noise_scale(self):
        with TemporaryDirectory() as tmp:
            data, _ = load_event(observation(tmp, [36.], 1), tmp)
            starts = {tail: dict(n=1, name=str(tail), scatter=tail, x=[]) for tail in (False, True)}
            target = "burstsurveyor.science.temporal_selection"
            for improvement, scale, order in [(4.73, 5.02, [False]), (3., 2., [False]),
                                               (12., 5., [True, False])]:
                with self.subTest(improvement=improvement), (
                    patch(target + ".optimize", side_effect=lambda d, start, *a, **kw: start)
                ), patch(target + "._profile", side_effect=[(6400., None), (6400.+improvement, None)]), (
                    patch(target + "._comparison", return_value=scale)
                ):
                    choices = _rank_geometry(data, starts, [], [])
                    self.assertEqual([row["scatter"] for (_, row, _, _), _ in choices], order)

    def test_bright_bimodal_spectrum_preserves_dispersion(self):
        arrays, truth = inject("lobes_1024", 710300)
        arrays["data_full"] += (80./35.-1.) * arrays["truth"]
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "bright.npz"
            np.savez(source, **arrays)
            primary = fit_event(source, None)
            export = export_event(source, primary, Path(tmp) / "fit.npz", None)
        self.assertEqual(export["status"], "provisional")
        self.assertEqual(export["selected"]["n"], 1)
        self.assertFalse(export["selected"]["scatter"])
        self.assertAlmostEqual(export["fitburst_parameters"]["dm"][0], truth["dm"], delta=.025)

    def test_structured_spectra_survive_native_export(self):
        for case, seed in (("patchy_pair", 710000), ("scattered_lobes", 710100),
                           ("lobes_1024", 710300)):
            arrays, truth = inject(case, seed)
            with self.subTest(case=case), TemporaryDirectory() as tmp:
                source = Path(tmp) / "source.npz"
                np.savez(source, **arrays)
                fit = fit_event(source, None)
                native = export_event(source, fit, Path(tmp) / "out.npz", None)
                self.assertEqual(native["status"], "provisional")
                json.dumps((fit, native), allow_nan=False)
                self.assertNotIn("rejected_reduction", native)
                winner = native["selected"]
                n = len(truth["times"])
                self.assertEqual(winner["n"], n)
                np.testing.assert_allclose(winner["x"][1:5*n:5], truth["times"], atol=.5)
                trial = fit["bounded_review"]["temporal_selection"]["trials"][-1]
                held = trial["candidate_gains"]
                if case == "patchy_pair":
                    self.assertGreater(held["temporal_2_merge_seed"], held["temporal_2_drop_weakest"])
                elif case == "scattered_lobes":
                    self.assertIn("temporal_1_merge_seed_null", held)
                    self.assertIn("temporal_1_drop_weakest_null", held)
                    params = native["fitburst_parameters"]
                    self.assertAlmostEqual(params["dm"][0], truth["dm"], delta=.03)
                    self.assertAlmostEqual(1000*params["scattering_timescale"][0], truth["tau"], delta=1.5)
                else:
                    self.assertEqual(trial["spectrum"], "pooled")
                    self.assertEqual(fit["selected"]["band_count"], 24)
                    a = np.asarray(winner["channel_amplitudes"])
                    for band in np.array_split(a, 24):
                        np.testing.assert_array_equal(band, np.broadcast_to(band[0], band.shape))

    def test_blocked_amplitudes_exclude_held_pixels(self):
        with TemporaryDirectory() as tmp:
            data, _ = load_event(observation(tmp, [36.], 1), tmp)
            data.rho_channel = .5
            self.assertTrue(_blocked(data))
            row = dict(n=1, scatter=False, x=[0., 36., np.log(2.5), 0., 0., 0.])
            bands = np.array_split(np.arange(len(data.indices)), 4)
            left, right = _folds(bands[0], True)
            np.testing.assert_array_equal(left, [0, 1, 6, 7])
            _, before = _profile(data, row, bands)
            data.e.raw[data.indices[0], 36] += 200
            _, after = _profile(data, row, bands)
            np.testing.assert_array_equal(after[left], before[left])
            self.assertTrue(np.all(after[right] > before[right]))

    def test_validation_amplitude_does_not_see_held_channel(self):
        with TemporaryDirectory() as folder:
            data, _ = load_event(observation(folder, [36.], 1), folder)
            row = dict(n=1, scatter=False, x=[0., 36., np.log(2.5), 0., 0., 0.])
            bands = np.array_split(np.arange(len(data.indices)), 4)
            data.rho_channel = 0.
            self.assertFalse(_blocked(data))
            _, prediction = _profile(data, row, bands)
            data.e.raw[data.indices[0], 36] += 200
            _, changed = _profile(data, row, bands)
            np.testing.assert_array_equal(changed[::2], prediction[::2])
            self.assertGreater(changed[1, 0], prediction[1, 0])

    def test_two_bright_bands_are_not_two_arrivals(self):
        with TemporaryDirectory() as folder:
            t = np.arange(128)
            b = np.linspace(-1, 1, 64)
            spectra = np.exp(-.5*((np.abs(b)-.55)/.15)**2)
            raw = np.random.default_rng(39).normal(size=(len(b), len(t)))
            raw += 8*spectra[:, None]*np.exp(-.5*((t-46)/2.)**2)
            path = Path(folder)/"example.npz"
            grid = dict(res_time=.001, res_freq=6.25, freqs_bin0=400., times_bin0=0., is_dedispersed=True)
            np.savez(path, data_full=raw, metadata=json.dumps(grid))
            result = fit_event(path, None)
            self.assertEqual(result["selected"]["n"], 1)
            self.assertEqual(result["selected"]["model"], "channel-amplitudes-v1")
            self.assertFalse(result["selected"]["scatter"])
            for backend in ["internal"] + (["fitburst"] if find_spec("fitburst") else []):
                out = Path(folder)/f"{backend}.npz"
                native = export_event(path, result, out, None, exporter=backend)
                self.assertEqual(native["status"], "provisional", native["reasons"])
                self.assertEqual(native["selected"]["n"], 1)
                self.assertAlmostEqual(native["selected"]["x"][1], 46., delta=.4)
                with np.load(out) as a:
                    self.assertTrue(np.all(a["channel_amplitudes"] >= 0))
                    self.assertEqual(a["channel_amplitudes"].shape, (64, 1))
                    self.assertLess(np.std(raw-a["prediction"]), 1.05)

    def test_blended_pulses_occupying_different_bands(self):
        with TemporaryDirectory() as folder:
            t = np.arange(144)
            b = np.linspace(-1, 1, 64)
            raw = np.random.default_rng(847).normal(size=(len(b), len(t)))
            for center, peak in [(48., -.48), (51.4, .48)]:
                spectrum = np.exp(-.5*((b-peak)/.33)**2)
                raw += 6*spectrum[:, None]*np.exp(-.5*((t-center)/2.)**2)
            path = Path(folder)/"blended.npz"
            grid = dict(res_time=.001, res_freq=6.25, freqs_bin0=400., times_bin0=0., is_dedispersed=True)
            np.savez(path, data_full=raw, metadata=json.dumps(grid))
            fit = fit_event(path, None)
            self.assertEqual(fit["selected"]["n"], 2)
            np.testing.assert_allclose(fit["selected"]["x"][1:10:5], [48.,51.4], atol=.5)

    def test_tail_injected_by_independent_cdf(self):
        with TemporaryDirectory() as folder:
            freq = 400. + 6.25*(.5 + np.arange(64))
            sigma, tau, arrival, dm = 2., 6., 46.2, .12
            delay = dm/2.41e-4*(freq**-2 - 600.**-2)/.001
            edges = np.arange(193)-.5
            shape = tau/sigma*(freq/600.)**-4
            cdf = exponnorm.cdf((edges[None, :]-arrival-delay[:, None])/sigma, shape[:, None])
            raw = np.random.default_rng(382).normal(size=(64, 192)) + 48*np.diff(cdf,axis=1)
            path = Path(folder)/"tail.npz"
            grid = dict(res_time=.001, res_freq=6.25, freqs_bin0=400., times_bin0=0., is_dedispersed=True)
            np.savez(path, data_full=raw, metadata=json.dumps(grid))
            fit = fit_event(path, None)
            native = export_event(path, fit, Path(folder)/"pred.npz", None)
            self.assertEqual(native["status"], "provisional")
            self.assertEqual(native["selected"]["n"], 1)
            self.assertTrue(native["selected"]["scatter"])
            physical = native["fitburst_parameters"]
            self.assertAlmostEqual(physical["arrival_time"][0]*1000, arrival, delta=.5)
            self.assertAlmostEqual(physical["scattering_timescale"][0]*1000, tau, delta=1.)
            self.assertAlmostEqual(physical["dm"][0], dm, delta=.05)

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
