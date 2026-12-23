"""Conditional residual checks and limits of the exported fit."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from burstsurveyor import fit, verify
from burstsurveyor._storage import sha256
from burstsurveyor.diagnostics import component_omissions, diagnose, temporal_screen
from burstsurveyor.review import fit_checks
from burstsurveyor.science.residuals import discover, evidence


def data_for_screen(extra=False, amplitude=False, negative=False):
    rng = np.random.default_rng(418)
    nf, nt = 64, 256
    t = np.arange(nt)
    model = np.broadcast_to(5*np.exp(-.5*((t-100)/5)**2), (nf, nt)).copy()
    raw = model + rng.normal(size=(nf, nt))
    if extra:
        raw[:32] += 1.0*np.exp(-.5*((t-180)/3)**2)
    if amplitude:
        raw = (np.linspace(.3, 3, nf)[:, None] * model) + rng.normal(size=(nf, nt))
    if negative:
        raw -= 2*np.exp(-.5*((t-102)/1.5)**2)
    e = SimpleNamespace(raw=raw, length=nt, frequency=np.linspace(800, 400, nf),
                        coords=SimpleNamespace(dt=.001),
                        tiles=lambda ids: (ids[i:i+8] for i in range(0, len(ids), 8)))
    data = SimpleNamespace(e=e, indices=np.arange(nf), base=np.zeros(nf), var=np.ones(nf), rho_freq=0., noise_time=(t < 40) | (t > 220))
    return data, model


class DiagnosticTests(unittest.TestCase):
    def test_export_limits_are_visible_without_a_large_residual(self):
        event = {"status": "provisional", "residual_peak": 0.1}
        for termination in ("wall_limit", "work_limit", "iteration_limit"):
            native = {"analytic_incumbent": {"termination": termination}, "selected": {"n": 1}}
            self.assertEqual(fit_checks(event, native, {})["flags"], ["budget_limited"])
        stalled = {"selected": {"termination": "stalled", "active_bounds": [0]}}
        self.assertEqual(fit_checks(event, stalled, {})["flags"], ["stalled", "parameter_boundary"])
        primary = {"bounded_review": {"temporal_selection": {"status": "incomplete"}}}
        self.assertIn("incomplete_count_search", fit_checks(event, {}, primary)["flags"])

    def test_separate_faint_pulse_is_reviewed_without_modifying_pixels(self):
        data, model = data_for_screen(extra=True)
        before = model.copy()
        screen = temporal_screen(data, model)
        self.assertTrue(any(w["sign"] == "positive" and w["time_bins"][0] <= 180 < w["time_bins"][1] for w in screen["windows"]))
        np.testing.assert_array_equal(model, before)

    def test_spectral_amplitude_alone_does_not_request_a_pulse(self):
        data, model = data_for_screen(amplitude=True)
        self.assertEqual(temporal_screen(data, model)["windows"], [])

    def test_negative_trough_replicates_on_other_channels(self):
        data, model = data_for_screen(negative=True)
        screen = temporal_screen(data, model)
        self.assertTrue(any(w["sign"] == "negative" for w in screen["windows"]))

    def test_strong_separate_peak_is_alerted_on_native_pixels(self):
        data, model = data_for_screen()
        data.e.raw[:32] += 3*np.exp(-.5*((np.arange(256)-180)/3)**2)
        result = component_omissions(data, model)
        self.assertTrue(result["missing"])
        self.assertTrue(any(abs(w["time_bin"]-180)<5 for w in result["missing"]))
        np.testing.assert_array_equal(model, data_for_screen()[1])

    def test_spectral_rescaling_is_not_a_missing_peak(self):
        data, model = data_for_screen(amplitude=True)
        result = component_omissions(data, model)
        self.assertEqual(result["missing"], [])

    def test_two_resolved_peaks_merged_into_one_are_alerted(self):
        data, _ = data_for_screen()
        t = np.arange(256)
        rng = np.random.default_rng(138)
        data.e.raw = (5*np.exp(-.5*((t-100)/3)**2)+5*np.exp(-.5*((t-120)/3)**2))[None, :] + rng.normal(size=(64,256))
        merged = np.broadcast_to(5*np.exp(-.5*((t-110)/12)**2), (64,256)).copy()
        self.assertTrue(component_omissions(data, merged)["missing"])

    def test_width_error_at_existing_peak_is_information_only(self):
        data, _ = data_for_screen()
        broad = np.broadcast_to(5*np.exp(-.5*((np.arange(256)-100)/9)**2), (64,256)).copy()
        self.assertEqual(component_omissions(data, broad)["missing"], [])

    def test_one_bad_channel_does_not_create_an_omission_alert(self):
        data, model = data_for_screen()
        data.e.raw[3,180] += 1000
        self.assertEqual(component_omissions(data, model)["missing"], [])

    def test_missing_pulse_in_crowded_fit_is_visible_without_refitting(self):
        with tempfile.TemporaryDirectory() as temp:
            run, source = Path(temp) / "run", Path(temp) / "seven.npz"
            box_data(source)
            result = fit(source, run, workers=1)
            event, = result["events"]
            seal = sha256(run / "seal.json")
            report = diagnose(run, event["id"], source)
            json.dumps(report, allow_nan=False)
            self.assertEqual(report["component_review"]["component_count"], event["components"])
            self.assertIsNotNone(report["termination"])
            if event["components"] < 7:
                self.assertIn("possible_missing_component", report["flags"])
                self.assertTrue(report["component_omissions"]["missing"])
            self.assertEqual(sha256(run / "seal.json"), seal)
            self.assertEqual(verify(run), result)


def box_data(path):
    channels, bins = 64, 300
    rng = np.random.default_rng(7664)
    f = 400 + (np.arange(channels) + 0.5) * 6.25
    t = np.arange(bins)
    raw = rng.normal(size=(channels, bins))
    for i, (peak, pivot) in enumerate(
        zip((33, 72, 114, 153, 191, 234, 270), (430, 510, 580, 660, 715, 470, 625))
    ):
        raw += (
            (8 - 0.55 * i)
            * np.exp(-0.5 * ((f - pivot) / 48) ** 2)[:, None]
            * np.exp(-0.5 * ((t - peak) / 2.2) ** 2)
        )
    grid = dict(
        res_time=0.0005,
        res_freq=6.25,
        freqs_bin0=400.0,
        times_bin0=0.0,
        is_dedispersed=True,
    )
    np.savez_compressed(
        path, data_full=raw.astype("float32"), metadata=np.array(json.dumps(grid))
    )


class ResidualDiscoveryTests(unittest.TestCase):
    @staticmethod
    def data(raw):
        ids = np.arange(len(raw))
        event = SimpleNamespace(
            raw=raw, length=raw.shape[1],
            tiles=lambda rows: (rows[i:i + 8] for i in range(0, len(rows), 8)),
        )
        return SimpleNamespace(e=event, base=raw.mean(axis=1), var=np.ones(len(raw)), indices=ids)

    def test_broad_weak_pulse_on_fine_grid_replicates_on_other_channels(self):
        rng = np.random.default_rng(78219)
        time = np.arange(32768)
        raw = rng.normal(size=(64, len(time))).astype(np.float32)
        raw += .055 * np.exp(-.5 * ((time - 12000) / 700)**2)
        data = self.data(raw)
        packet = discover(data, data.indices[::2], None)
        self.assertIsNotNone(packet)
        first, last = packet["time_bins"]
        self.assertGreater(last - first, 64)
        self.assertLess(first, 12000)
        self.assertGreater(last, 12000)
        self.assertGreater(evidence(data, data.indices[1::2], None, packet), 3)

    def test_spectral_amplitude_mismatch_is_not_a_new_temporal_pulse(self):
        rng = np.random.default_rng(9216)
        time = np.arange(2048)
        pulse = np.exp(-.5 * ((time - 900) / 25)**2)
        model = np.broadcast_to(2 * pulse, (64, len(time))).copy()
        spectrum = 1 + .7 * np.sin(np.arange(64) / 4)
        raw = (spectrum[:, None] * model + rng.normal(size=model.shape)).astype(np.float32)
        data = self.data(raw)
        self.assertIsNone(discover(data, data.indices[::2], model))

    def test_missing_pulse_survives_spectral_amplitude_projection(self):
        rng = np.random.default_rng(44319)
        time = np.arange(4096)
        model = np.broadcast_to(3 * np.exp(-.5 * ((time - 900) / 30)**2), (64, len(time))).copy()
        scale = 1 + .5 * np.cos(np.arange(64) / 3)
        raw = scale[:, None] * model + rng.normal(size=model.shape)
        raw[16:48] += .5 * np.exp(-.5 * ((time - 2800) / 150)**2)
        data = self.data(raw)
        packet = discover(data, data.indices[::2], model)
        self.assertIsNotNone(packet)
        self.assertLess(packet["time_bins"][0], 2800)
        self.assertGreater(packet["time_bins"][1], 2800)
        self.assertGreater(evidence(data, data.indices[1::2], model, packet), 3)
