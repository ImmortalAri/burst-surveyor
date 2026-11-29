from itertools import permutations
import json
from pathlib import Path
import tempfile
from time import perf_counter
from types import SimpleNamespace
import unittest

import numpy as np

from burstsurveyor.science.engine import Data, Event
from burstsurveyor.science.fit import fit_event, load_config
from burstsurveyor.science.refinement import added_overlap, minimum_weight_arrival_pairing, noise_units, select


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

    def test_unpenalized_rule_reproduces_the_archived_single_pulse_choice(self):
        # Refit with v0.4.1 on the same input, using its original near-tie selector.
        fit = fit_pulses(17, penalized_refinement=False)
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
        config = dict(load_config(), refinement_penalty=1.0, refinement_fraction=0.0005)
        base = dict(n=1, scatter=False, x=[0] * 6, gain=100., rms_gain=50.)
        candidate = dict(base, scatter=True, x=[0] * 7, gain=103., rms_gain=51.)
        self.assertIs(select([candidate], base, config, (2., 1.)), base)
        candidate.update(gain=102., rms_gain=52.)
        self.assertIs(select([candidate], base, config, (2., 1.)), base)
        candidate.update(gain=103.)
        self.assertIs(select([candidate], base, config, (2., 1.)), candidate)

    def test_relative_floor_scales_with_gain_and_degenerate_overlap(self):
        config = dict(load_config(), refinement_penalty=1.0, refinement_fraction=0.0005)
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

    def test_assignment_matches_exhaustive_search_in_both_orientations(self):
        left, right = [18., -2., 6.], [6.5, 40., -2.25, 17.]
        exhaustive = min(permutations(range(len(right)), len(left)),
                         key=lambda js: sum(abs(left[i] - right[j]) for i, j in enumerate(js)))
        expected = [(i, j, abs(left[i] - right[j])) for i, j in enumerate(exhaustive)]
        self.assertEqual(minimum_weight_arrival_pairing(left, right), expected)
        self.assertEqual(minimum_weight_arrival_pairing(right, left),
                         sorted((j, i, offset) for i, j, offset in expected))
        self.assertEqual(minimum_weight_arrival_pairing([], right), [])
        self.assertEqual(minimum_weight_arrival_pairing(left, []), [])

    def test_fifteen_arrivals_pair_in_under_ten_milliseconds(self):
        left = np.arange(15, dtype=float)
        right = np.arange(16, dtype=float)[::-1]
        elapsed = []
        for _ in range(3):
            start = perf_counter()
            pairs = minimum_weight_arrival_pairing(left, right)
            elapsed.append(perf_counter() - start)
        self.assertEqual(pairs, [(i, 15-i, 0.0) for i in range(15)])
        self.assertLess(min(elapsed), 0.010)

    def test_each_higher_component_count_must_improve_on_the_selected_fit(self):
        def row(times, primary, alternate):
            components = [[0., t, 0., 0., 0.] for t in times]
            return dict(n=len(times), x=np.ravel(components).tolist() + [0.], scatter=False,
                        gain=float(primary), rms_gain=float(alternate))

        config = dict(load_config(), refinement_penalty=1.0, refinement_fraction=0.001)
        base = row([7], 100, 100)
        pair = row([7, 20], 140, 140)
        challengers = [
            row([7, 20, 35], 141, 141),  # One gain unit for a third pulse.
            row([7, 20, 35], 149, 141),  # Insufficient alternate gain.
            row([7, 20, 20.2], 149, 149),  # Overlap adds a higher hurdle.
        ]
        for triple in challengers:
            for rows in ([pair, triple], [triple, pair]):
                self.assertIs(select(rows, base, config, (1., 1.)), pair)
        decisive = row([7, 20, 35], 149, 149)
        self.assertIs(select([decisive, *challengers, pair], base, config, (1., 1.)), decisive)

    def test_same_complexity_requires_both_gains_and_breaks_ties_deterministically(self):
        base = dict(name="start", n=1, scatter=False, x=[0.] * 6, gain=1000., rms_gain=500.)
        weak = dict(base, name="weak", gain=1002., rms_gain=500.2)
        self.assertIs(select([weak], base, load_config(), (1., 1.)), base)
        a = dict(weak, name="a", rms_gain=501.)
        b = dict(a, name="b")
        for rows in ([a, weak, b], [b, a, weak]):
            self.assertIs(select(rows, base, load_config(), (1., 1.)), a)

    def test_noise_units_ignore_unusable_primary_and_alternate_variances(self):
        data = SimpleNamespace(y=np.zeros((2, 4)), noise_time=np.array([True, False, False, True]),
                               rho=0., rho_freq=0., indices=np.arange(6),
                               var=np.array([8., 5., 1., np.nan, 0., -1.]),
                               rms_var=np.array([4., 0., np.nan, 2., 6., 1.]))
        self.assertEqual(noise_units(data), (1., 2.))
        data.rms_var[0] = np.inf
        self.assertEqual(noise_units(data), (1., 1.))

    def test_noise_units_on_short_masks_and_strong_correlation(self):
        data = SimpleNamespace(y=np.array([[1., 1., 1.]]), rho=0.8, rho_freq=0.0,
                               indices=np.arange(1), var=np.ones(1), rms_var=np.ones(1))
        for mask in ([False, False, False], [True, False, False], [True, False, True]):
            data.noise_time = np.asarray(mask)
            np.testing.assert_allclose(noise_units(data), [9., 9.])
        data.rho = 1.0
        np.testing.assert_allclose(noise_units(data), [9., 9.])

    def test_time_correlation_excludes_pairs_across_mask_gaps(self):
        raw = np.random.default_rng(7).normal(size=(12, 20))
        grid = dict(res_time=0.001, res_freq=1.0, freqs_bin0=600., times_bin0=0.)
        train = np.tile([True, True, False, False], 5)
        event = Event(raw, grid, load_config())
        data = Data(event, train, ~train, np.arange(20) // 4)
        # The shortened vector has enough neighbours, but the native grid has
        # at most five adjacent off-burst pairs. It cannot estimate rho here.
        self.assertGreaterEqual(data.noise_time.sum() - 1, data.c["min_noise_pairs"])
        self.assertEqual(data.off_pairs, np.count_nonzero(data.noise_time[1:] & data.noise_time[:-1]))
        self.assertLess(data.off_pairs, data.c["min_noise_pairs"])
        self.assertEqual(data.rho, 0.)
