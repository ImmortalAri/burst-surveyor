"""Physical units, bin integration, analytic derivatives and invariants."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import ndtr

from burstsurveyor.science.amplitudes import amplitude_solve
from burstsurveyor.science.engine import Event, InputError
from burstsurveyor.science.fit import load_config
from burstsurveyor.science.model import Coordinates, pulse, scattered_edge
from burstsurveyor.science.objective import ReconstructionData, score


class ModelTests(unittest.TestCase):
    def test_scattering_cdf_and_partials_against_exponential_convolution(self):
        # Directly integrate a delayed Gaussian over exponentially distributed
        # delays. This avoids using the closed-form EMG as its own reference.
        v = np.array([-3., -.25, 0., 1., 4.])
        sigma = 1.4
        for ratio in (0.01, 1., 55.01, 1e4, 1e8):
            tau = sigma / ratio

            def integrand(s):
                z = (v - tau*s) / sigma
                density = np.exp(-0.5*z**2) / np.sqrt(2*np.pi)
                return np.exp(-s)*np.array([
                    ndtr(z), density/sigma, -z*density, -s*tau/sigma*density,
                ])

            expected, _ = quad_vec(integrand, 0., np.inf, epsabs=1e-13, epsrel=1e-13)
            with self.subTest(ratio=ratio):
                np.testing.assert_allclose(scattered_edge(v, sigma, tau), expected,
                                           rtol=1e-10, atol=2e-12)

    def test_fluence_and_first_moment_have_physical_units(self):
        f = np.array([780., 600., 420.])
        dt = .0005
        coords = Coordinates(f, dt, f)
        bins = np.arange(500.)
        dm = .45
        kdm = 1 / 2.41e-4
        x = np.array([np.log(7), 120., np.log(2), .3, -.18,
                      dm*kdm*np.ptp(f**-2)/dt, np.log(1.8)])
        physical = coords.parameters(x, 1, True)
        self.assertAlmostEqual(physical["residual_dm_pc_cm3"], dm)
        self.assertAlmostEqual(physical["fluence_intensity_seconds"][0], 7*dt)
        self.assertAlmostEqual(physical["gaussian_sigma_seconds"][0], 2*dt)
        p, _ = pulse(x, 1, True, coords, np.arange(len(f)), bins)
        z = np.log(f/600.)
        np.testing.assert_allclose(p.sum(axis=1)*dt, 7*dt*np.exp(z - 2*z*z), rtol=1e-11)
        expected = 120*dt + dm*kdm*(f**-2 - 600.**-2) + 1.8*dt*(f/600.)**-4
        np.testing.assert_allclose((p @ bins)*dt / p.sum(axis=1), expected, atol=1e-12)

    def test_shared_bin_edges_match_gapped_grid_and_finite_differences(self):
        f = np.linspace(420., 780., 8)
        coords = Coordinates(f, .001, f)
        coords.channel_time_offset_bins = np.linspace(-.44, .37, len(f))
        channels, bins = np.arange(len(f)), np.arange(128.)
        keep = bins % 6 < 4
        x = np.array([1., 40.5, -1.8, .2, -.3, 3., 51., .4, -.5, -.1, 1.2])
        for scatter in (False, True):
            params = np.r_[x, .5] if scatter else x
            y, grad = pulse(params, 2, scatter, coords, channels, bins, True)
            sparse, partials = pulse(params, 2, scatter, coords, channels, bins[keep], True)
            np.testing.assert_allclose(y[:, keep], sparse, atol=1e-12)
            np.testing.assert_allclose(grad[..., keep], partials, atol=1e-12)
            for i, step in enumerate(np.eye(len(params))*1e-6):
                plus = pulse(params+step, 2, scatter, coords, channels, bins)[0]
                minus = pulse(params-step, 2, scatter, coords, channels, bins)[0]
                np.testing.assert_allclose(grad[i], (plus-minus)/2e-6, atol=5e-8, rtol=1e-5)


class ObjectiveTests(unittest.TestCase):
    grid = dict(freqs_bin0=400., res_freq=6.25, res_time=.001)

    def test_nnls_uses_same_offset_quadrature_as_grouped_refinement(self):
        raw = np.random.default_rng(72).normal(size=(64, 80))
        event = Event(raw, self.grid, load_config())
        event.coords.channel_time_offset_bins = np.resize([.4, -.4, 0.], len(raw))
        component = [np.log(8.), 35.4, -1., 0., 0.]
        x = np.array(component*2 + [0.])
        raw += pulse(x, 2, False, event.coords, np.arange(len(raw)), np.arange(80.))[0]
        data = ReconstructionData(event)
        for native in (False, True):
            solution, receipt = amplitude_solve(data, x, 2, False, native)
            self.assertEqual(receipt["rank"], 1)
            self.assertTrue(np.all(np.asarray(receipt["amplitudes"]) >= 0))
            replay = data.evaluation(solution, 2, False, native, False)[0]
            self.assertAlmostEqual(replay, receipt["loss"], places=8)

    def test_nonconvergent_nnls_is_a_rejected_trial(self):
        raw = np.random.default_rng(85).normal(size=(48, 96))
        data = ReconstructionData(Event(raw, self.grid, load_config()))
        with patch("burstsurveyor.science.amplitudes.nnls", side_effect=RuntimeError("iteration limit")):
            with self.assertRaisesRegex(ValueError, "did not converge"):
                amplitude_solve(data, [1., 40., 0., 0., 0., 0.], 1, False, False)

    def test_both_weights_and_scores_ignore_constant_channel_offsets(self):
        raw = np.random.default_rng(23).normal(size=(64, 80))
        raw[:, -1] += 3.
        model = dict(n=1, scatter=False, x=[0., 77., 0., 0., 0., 0.])
        a, b = [ReconstructionData(Event(y, self.grid, load_config()))
                for y in (raw, raw + np.arange(len(raw))[:, None])]
        np.testing.assert_allclose(a.rms_var, raw.var(axis=1))
        np.testing.assert_allclose(a.var, b.var)
        np.testing.assert_allclose(a.rms_var, b.rms_var)
        np.testing.assert_allclose(score(a, model), score(b, model))

    def test_invalid_grid_and_missing_noise_fail_before_optimization(self):
        raw = np.ones((64, 80))
        for grid in (dict(self.grid, res_freq=1e-30), dict(self.grid, res_time=0.),
                     dict(self.grid, freqs_bin0=-500.)):
            with self.assertRaises(InputError):
                Event(raw, grid, load_config())
        raw[:, 35] += 10.
        with self.assertRaisesRegex(InputError, "positive channel noise"):
            ReconstructionData(Event(raw, self.grid, load_config()))
