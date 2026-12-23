"""Native frequency correlation and constrained profiled geometry."""

import unittest

import numpy as np

from burstsurveyor.science.engine import Data, Event
from burstsurveyor.science.fit import load_config
from burstsurveyor.science.scintillation import Objective, geometry_indices, optimize, shapes


def dataset(raw, *, usable=None, off=None, **config):
    grid = dict(freqs_bin0=400., res_freq=400./len(raw), res_time=.001)
    event = Event(raw, grid, dict(load_config(), **config))
    return Data(event, np.arange(len(raw)) if usable is None else usable,
                np.ones(len(raw)), np.arange(raw.shape[1]) if off is None else off)


class FrequencyCorrelationTests(unittest.TestCase):
    def test_short_range_correlation_lost_by_grouping(self):
        noise = np.random.default_rng(178).normal(size=(512, 192))
        rho = .70
        for i in range(1, len(noise)):
            noise[i] = rho*noise[i-1] + np.sqrt(1-rho**2)*noise[i]
        data = dataset(noise)
        self.assertAlmostEqual(data.rho_channel, rho, delta=.02)
        self.assertLess(data.rho_freq, .2)

    def test_mask_gaps_zero_variance_and_tile_boundaries(self):
        raw = np.random.default_rng(30).normal(size=(10, 72))
        raw[1] = raw[0] + raw[1]
        raw[3] = -raw[1]  # channel 2 is masked
        raw[5] += raw[4]
        raw[7] = 0.
        off = np.arange(60)
        raw[:, 60:] += 50.  # strong common signal outside the noise estimator
        usable = np.array([0, 1, 3, 4, 5, 7, 8])
        expected = np.mean([np.corrcoef(raw[i, off], raw[i+1, off])[0, 1] for i in (0, 3, 4)])
        original = raw.copy()
        for size in (1, 2, 48):
            data = dataset(raw, usable=usable, off=off, channel_tile=size)
            self.assertAlmostEqual(data.rho_channel, expected)
        np.testing.assert_array_equal(raw, original)
        self.assertEqual(dataset(raw, off=off[:4]).rho_channel, 0.)
        self.assertEqual(dataset(raw, usable=usable[::2]).rho_channel, 0.)


class ProfiledGeometryTests(unittest.TestCase):
    def test_grouped_profiled_timing_uses_phase_quantiles_on_training_bins(self):
        data = dataset(np.zeros((64, 90)))
        data.e.coords.channel_time_offset_bins = np.resize([-.4, 0., .4], 64)
        data.group_phases = np.random.default_rng(952).uniform(-.4, .4, (4, len(data.reps)))
        x = np.array([0., 31.4, -1., 0., 0., .5])
        prediction = data.grouped_pulse(x, 1, False)[0]
        data.y = 3*prediction*data.group_norm[:, None]
        train = np.arange(data.e.length) % 6 < 4
        obj = Objective(data, train, native=False)
        loss, g, _, a = obj.evaluate(x, 1, False, derivative=True, keep=True)
        np.testing.assert_allclose(a, 3., atol=1e-12)
        np.testing.assert_allclose(g, 0., atol=1e-12)
        self.assertLess(loss, 1e-20)

    def test_pooled_gradient_and_tiling_across_mask_gaps(self):
        raw = np.zeros((43, 96))
        ids = np.delete(np.arange(len(raw)), [1, 4, 5, 6, 20, 36])
        data = dataset(raw, usable=ids)
        data.e.coords.channel_time_offset_bins = np.linspace(-.35, .35, len(raw))
        x = np.array([0., 31., .5, 0., 0., 0., 40., .8, 0., 0., .4, .1])
        h, _ = shapes(x, 2, True, data.e.coords, ids, data.t)
        bands = np.array_split(ids, 6)
        expected = np.repeat([[3+j, 10-j] for j in range(6)], list(map(len, bands)), axis=0)
        raw[ids] = np.einsum("ctn,cn->ct", h, expected) + ids[:, None]
        obj = Objective(data, data.train, native=True, band_count=6)
        np.testing.assert_allclose(obj.evaluate(x, 2, True, keep=True)[3], expected)

        x[1] -= .45
        direct = obj.evaluate(x, 2, True, derivative=True, keep=True)
        data.c["tile_derivative_cells"] = 900  # force tiled QR even without a Jacobian
        tiled = obj.evaluate(x, 2, True, derivative=True, keep=True)
        for a, b in zip(direct, tiled):
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
        for i, j in enumerate(geometry_indices(2, True)):
            step = np.eye(len(x))[j]*1e-5
            delta = obj.evaluate(x+step, 2, True)[0] - obj.evaluate(x-step, 2, True)[0]
            self.assertAlmostEqual(tiled[1][i], -delta/4e-5, delta=1e-7)

    def fit(self, arrival, **kwargs):
        # A symmetric pulse narrower than the allowed minimum. The derivative
        # in log width points out of bounds even at the constrained optimum.
        t = np.arange(81.)
        data = dataset(np.tile(10*np.exp(-.5*(t-40)**2), (32, 1)), sigma_min=2.)
        x = np.array([0., arrival, 0., 0., 0., 0.])
        seed = dict(n=1, scatter=False, x=x.tolist())
        row = optimize(data, seed, data.train, native=True, deadline=np.inf, **kwargs)
        return data, np.array(row["x"]), row

    def test_projects_initial_seed_and_stops_at_constrained_optimum(self):
        _, x, row = self.fit(40., iterations=2)
        self.assertEqual(x[2], np.log(2.))
        self.assertEqual(row["termination"], "projected_gradient")
        self.assertEqual(row["accepted"], 0)

    def test_bound_variable_does_not_distort_coupled_free_step(self):
        data, x, row = self.fit(41., iterations=1, step_loss_stop=np.inf)
        start = np.array([0., 41., np.log(2.), 0., 0., 0.])
        obj = Objective(data, data.train, native=True)
        _, g, h, _ = obj.evaluate(start, 1, False, derivative=True)
        self.assertLess(g[1], 0.)
        free = [0, 2]  # arrival and DM
        reduced = h[np.ix_(free, free)]
        step = np.linalg.solve(reduced + .01*np.diag(np.diag(reduced)), g[free])
        np.testing.assert_allclose(x[[1, 5]], start[[1, 5]] + step, atol=1e-12)
        self.assertEqual(x[2], np.log(2.))
        self.assertEqual(row["termination"], "small_training_gain")
