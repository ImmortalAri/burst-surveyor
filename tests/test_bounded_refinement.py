import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from burstsurveyor.science.fit import fit_event, load_config
from burstsurveyor.science.refinement import added_overlap, noise_units, select


def fit_pulses(seed, *, second=False, bandpass=False, **options):
    rng = np.random.default_rng(seed)
    channels, bins = 32, np.arange(96)
    raw = rng.normal(size=(channels, len(bins)))
    spectrum = np.ones(channels)
    if bandpass:
        raw += 0.22 * rng.normal(size=len(bins))  # Common channel noise.
        spectrum += 0.15 * np.sin(np.arange(channels) * 0.7)
    raw += 4.0 * spectrum[:, None] * np.exp(-0.5 * ((bins - 45.0) / 1.7) ** 2)
    if second:
        raw += 2.6 * np.exp(-0.5 * ((bins - 49.5) / 1.7) ** 2)
    grid = dict(res_time=0.001, res_freq=12.5, freqs_bin0=400.0,
                times_bin0=0.0, is_dedispersed=True)
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "observation.npz"
        np.savez(path, data_full=raw.astype("float32"), metadata=json.dumps(grid))
        return fit_event(path, scratch, **options)


class BoundedRefinementTests(unittest.TestCase):
    def test_single_noisy_pulse_rejects_overlapping_split(self):
        fit = fit_pulses(17, penalized_refinement=True)
        base = fit["fast_selected"]
        candidates = fit["bounded_review"]["spectral_review"]["candidates"]
        self.assertTrue(any(added_overlap(row, base, load_config())
                            and row["gain"] > base["gain"] for row in candidates))
        self.assertEqual(fit["selected"]["n"], 1)

    def test_single_pulse_with_bandpass_ripple(self):
        fit = fit_pulses(5, bandpass=True, penalized_refinement=True)
        review = fit["bounded_review"]["spectral_review"]
        self.assertGreater(len(review["candidates"]), 0)
        self.assertEqual(review["status"], "incumbent_retained")
        self.assertEqual(fit["selected"]["n"], 1)

    def test_blended_pair_survives_refinement(self):
        fit = fit_pulses(2, second=True, penalized_refinement=True)
        self.assertEqual(fit["fast_selected"]["n"], 1)
        selected = fit["selected"]
        self.assertEqual(selected["n"], 2)
        np.testing.assert_allclose(selected["x"][1:10:5], [45.0, 49.5], atol=0.6)

    def test_default_reproduces_the_archived_single_pulse_choice(self):
        # Refit with v0.4.1 on the same input, using its original near-tie selector.
        fit = fit_pulses(17)
        self.assertFalse(fit["bounded_review"]["penalized_refinement"])
        self.assertEqual(fit["selected"]["name"], "spectral_split_low_two_thirds_high_third_gaussian_native")
        self.assertEqual(fit["selected"]["n"], 2)
        self.assertAlmostEqual(fit["selected"]["gain"], 1496.051, delta=0.1)
        self.assertEqual(fit["bounded_review"]["stages"]["spectral"]["n"], 2)

    def test_only_bounded_mode_accepts_penalized_refinement(self):
        for mode in ("fast", "scintillation", "combined", "pulsar"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "requires bounded mode"):
                fit_event("missing.npz", ".", mode=mode, penalized_refinement=True)
        with self.assertRaisesRegex(ValueError, "boolean"):
            fit_event("missing.npz", ".", penalized_refinement="false")

    def test_added_parameters_must_clear_both_noise_floors(self):
        config = load_config()
        base = dict(n=1, scatter=False, x=[0] * 6, gain=100., rms_gain=50.)
        candidate = dict(base, scatter=True, x=[0] * 7, gain=103., rms_gain=51.)
        self.assertIs(select([candidate], base, config, (2., 1.)), base)
        candidate.update(gain=102., rms_gain=52.)
        self.assertIs(select([candidate], base, config, (2., 1.)), base)
        candidate.update(gain=103.)
        self.assertIs(select([candidate], base, config, (2., 1.)), candidate)

    def test_relative_floor_scales_with_gain_and_degenerate_overlap(self):
        config = load_config()
        base = dict(n=1, scatter=False, x=[0] * 6, gain=100000., rms_gain=50000.)
        candidate = dict(n=2, scatter=False, x=[0] * 11, gain=100080., rms_gain=50040.)
        self.assertIs(select([candidate], base, config, (1., 1.)), base)
        candidate["x"][6] = 3.
        self.assertIs(select([candidate], base, config, (1., 1.)), candidate)

    def test_an_existing_close_pair_does_not_penalize_a_separate_addition(self):
        old = dict(n=2, scatter=False, x=[0] * 11)
        old["x"][6] = 0.25
        candidate = dict(n=3, scatter=False, x=[0] * 16)
        candidate["x"][6], candidate["x"][11] = 0.25, 7.
        self.assertFalse(added_overlap(candidate, old, load_config()))

    def test_noise_penalty_uses_offpulse_groups_and_rescales_alternate_weight(self):
        data = SimpleNamespace(
            y=np.array([[-2., 0., 2., 90.], [0., 2., 4., 90.]]),
            noise_time=np.array([True, True, True, False]),
            rho=0.5, rho_freq=0.25, indices=np.arange(2),
            var=np.array([1., 2.]), rms_var=np.array([2., 4.]))
        np.testing.assert_allclose(noise_units(data), [20., 10.])
