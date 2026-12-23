"""Grouped and native residuals, parameter bounds, and damped nonlinear refinement."""

from dataclasses import dataclass
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .model import Coordinates, DISPERSION_SECONDS_MHZ2, _linear_pulse, pulse
from .amplitudes import (
    amplitude_solve,
    to_pivot,
    from_pivot,
    pivot_matrix,
    training_pivots,
    spectral_diagnostics,
)


class InputError(ValueError):
    pass


class Limit(RuntimeError):
    pass


def correlation(left, right):
    a = left.ravel()
    b = right.ravel()
    sa, sb = (np.std(a), np.std(b))
    return (
        float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
        if sa > 0 and sb > 0
        else 0.0
    )


class Event:
    def __init__(self, raw, grid, config):
        if raw.ndim != 2 or min(raw.shape) < 6:
            raise InputError("Unsupported raw array dimensions")
        self.raw, self.grid, self.config = (raw, grid, config)
        self.budget = config.get("_shared_budget", {"evaluations": 0, "native_work": 0})
        self.length = raw.shape[1]
        self.frequency = (
            grid["freqs_bin0"] + (np.arange(len(raw)) + 0.5) * grid["res_freq"]
        )
        if not np.isfinite(grid["res_time"]) or grid["res_time"] <= 0:
            raise InputError("Invalid time spacing")
        if np.any(np.diff(self.frequency) == 0) or not np.isfinite(self.frequency).all():
            raise InputError("Frequency channels must have distinct finite centres")
        try:
            with np.errstate(all="raise"):
                self.coords = Coordinates(self.frequency, grid["res_time"], self.frequency)
        except FloatingPointError as exc:
            raise InputError("Invalid dispersion or scattering frequency grid") from exc
        if config.get("periodic", False):
            period = grid.get("period_s")
            if period is None or not np.isclose(period, self.length * grid["res_time"], rtol=1e-9, atol=0):
                raise InputError("Pulsar mode requires period_s matching one complete rotation")
            self.coords.period_bins = float(self.length)
        self.group_size = max(1, int(np.ceil(len(raw) / config["frequency_groups"])))

    def tiles(self, indices, parameters=1):
        cells = self.config["tile_derivative_cells"]
        step = max(
            1,
            min(self.config["channel_tile"], cells // max(1, self.length * parameters)),
        )
        return (indices[i : i + step] for i in range(0, len(indices), step))


@dataclass
class Template:
    first: int
    last: int
    start: int
    width: int
    score: float
    coverage: float

    def record(self):
        return vars(self)


class Data:
    """One grouped view and one set of noise estimates for all fit stages."""

    def __init__(self, event, ids, var, off):
        self.e, self.c = event, event.config
        self.indices, self.var = ids, var
        self.sqrt_weight = 1 / np.sqrt(var)
        self.train = np.ones(event.length, bool)
        self.t = np.arange(event.length, dtype=float)
        self.noise_time = np.zeros(event.length, bool)
        self.noise_time[off] = True
        self.base = np.full(len(event.raw), np.nan)
        for ii in event.tiles(ids):
            self.base[ii] = event.raw[ii].mean(axis=1, dtype=float)
        labels = ids // event.group_size
        self.group_labels, starts, inverse = np.unique(labels, return_index=True, return_inverse=True)
        self.groups = np.split(ids, starts[1:])
        self.lookup = np.full(len(event.raw), -1, int)
        self.lookup[ids] = inverse
        self.group_norm = np.sqrt(np.bincount(inverse, weights=1 / var[ids]))
        self.reps = []
        self.y = np.empty((len(self.groups), event.length))
        for g, ii in enumerate(self.groups):
            w = 1 / var[ii]
            f = event.frequency[ii]
            self.reps.append(ii[np.argmin(abs(f - np.average(f, weights=w)))])
            self.y[g] = w @ (event.raw[ii] - self.base[ii, None]) / self.group_norm[g]
        self.reps = np.asarray(self.reps)
        self.profile = self.group_norm @ self.y / np.sum(self.group_norm**2)
        self.noise_scale = float(np.sqrt(np.median(var[ids])))
        self.fluence_scale = max(self.noise_scale, float(np.max(self.profile)))
        self._noise_correlations()

    def _noise_correlations(self):
        adjacent = self.noise_time & np.roll(self.noise_time, -1)
        if not self.c.get("periodic"):
            adjacent[-1] = False
        left = np.flatnonzero(adjacent)
        right = (left + 1) % self.e.length
        self.off_pairs = len(left)
        self.rho = self.rho_freq = self.rho_channel = 0.0
        if self.off_pairs >= self.c["min_noise_pairs"]:
            correlations = []
            for ii in self.e.tiles(self.indices):
                # Use the final channel mask and off-burst variances. Clip only
                # for estimating the nuisance correlation, never the fit.
                bound = 4 * np.sqrt(self.var[ii, None])
                a = self.e.raw[np.ix_(ii, left)].astype(float)
                b = self.e.raw[np.ix_(ii, right)].astype(float)
                for array in (a, b):
                    array -= np.median(array, axis=1, keepdims=True)
                    np.clip(array, -bound, bound, out=array)
                num = np.sum(a * b, axis=1)
                den = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
                correlations.extend(np.divide(num, den, out=np.zeros_like(num), where=den > 0))
            self.rho = float(np.clip(np.median(correlations), 0.0, self.c["max_noise_rho"]))
        if self.noise_time.sum() < self.c["min_noise_pairs"]:
            return
        self.rho_channel = self._channel_correlation(np.flatnonzero(self.noise_time))
        pairs = np.diff(self.group_labels) == 1
        if np.any(pairs):
            yoff = self.y[:, self.noise_time]
            yoff -= np.median(yoff, axis=1, keepdims=True)
            self.rho_freq = float(
                np.clip(correlation(yoff[:-1][pairs], yoff[1:][pairs]), 0.0, 0.65)
            )

    def _channel_correlation(self, off):
        """Mean off-burst Pearson correlation of adjacent native channels."""
        total, count = 0., 0
        for ii in self.e.tiles(self.indices):
            # Include each pair across tile boundaries once, never across masks.
            if ii[0] > 0 and self.lookup[ii[0] - 1] >= 0:
                ii = np.r_[ii[0] - 1, ii]
            y = self.e.raw[np.ix_(ii, off)].astype(float, copy=False)
            y -= y.mean(axis=1, keepdims=True)
            norms = np.sqrt(np.einsum("ij,ij->i", y, y))
            valid = norms > 0
            pairs = (np.diff(ii) == 1) & valid[:-1] & valid[1:]
            np.divide(y, norms[:, None], out=y, where=valid[:, None])
            total += np.einsum("ij,ij->i", y[:-1], y[1:])[pairs].sum()
            count += np.count_nonzero(pairs)
        return float(np.clip(total / max(1, count), 0., self.c["max_noise_rho"]))

    def scan(self, residual):
        """Search both signs using rectangular templates and empirical noise scales."""
        ntime = self.e.length
        nf = (len(self.e.raw) + self.e.group_size - 1) // self.e.group_size
        plane = np.zeros((nf, ntime))
        good = np.zeros((nf, ntime), dtype=int)
        plane[np.ix_(self.group_labels, self.train)] = residual
        good[np.ix_(self.group_labels, self.train)] = 1
        periodic = bool(self.c.get("periodic"))
        if periodic:
            plane = np.tile(plane, (1, 2))
            good = np.tile(good, (1, 2))
        summed = np.pad(plane.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        count = np.pad(good.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        tcount = np.r_[0, np.tile(self.train, 2 if periodic else 1).cumsum()]
        offcount = np.r_[0, np.tile(self.noise_time, 2 if periodic else 1).cumsum()]
        pos = neg = None
        for band in sorted(set(min(nf, value) for value in self.c["bands"]) | {nf}):
            f0 = np.unique(
                np.r_[np.arange(0, nf - band + 1, max(1, band // 2)), nf - band]
            )
            a, b = (f0[:, None], (f0 + band)[:, None])
            f_corr = 1 + 2 * self.rho_freq * (band - 1) / band
            for width in self.c["widths"]:
                if width > max(1, ntime // 3):
                    break
                start = np.arange(ntime if periodic else ntime-width+1)
                stop = start + width
                exposure = (
                    count[b, stop] - count[b, start] - count[a, stop] + count[a, start]
                )
                coverage = exposure / (band * width)
                eligible = (coverage >= self.c["template_coverage"]) & (
                    exposure >= self.c["template_min_cells"]
                )
                if not np.any(eligible):
                    continue
                raw = (
                    summed[b, stop]
                    - summed[b, start]
                    - summed[a, stop]
                    + summed[a, start]
                )
                t_corr = (
                    1
                    + 2 * self.rho * (width - 1) / width
                    + 2 * self.rho**2 * max(width - 2, 0) / width
                )
                value = raw / np.sqrt(np.maximum(exposure, 1) * f_corr * t_corr)
                off = eligible & (
                    offcount[stop] - offcount[start] == tcount[stop] - tcount[start]
                )
                sample = value[off]
                if len(sample) >= self.c["min_template_noise"]:
                    med = np.median(sample)
                    spread = 1.4826 * np.median(abs(sample - med))
                    value /= max(1.0, float(spread))
                for sign in (1, -1):
                    oriented = np.where(eligible, sign * value, -np.inf)
                    r, j = np.unravel_index(np.argmax(oriented), oriented.shape)
                    score = float(oriented[r, j])
                    best = pos if sign == 1 else neg
                    if best is None or score > best.score:
                        template = Template(
                            int(f0[r]),
                            int(f0[r] + band),
                            int(j),
                            width,
                            score,
                            float(coverage[r, j]),
                        )
                        if sign == 1:
                            pos = template
                        else:
                            neg = template
        return (pos, neg)

    def group_parts(self, x, n, scatter):
        pred = np.zeros_like(self.y)
        for ii in self.e.tiles(self.indices):
            p, _ = pulse(x, n, scatter, self.e.coords, ii, self.t)
            group = self.lookup[ii]
            starts = np.r_[0, np.flatnonzero(np.diff(group)) + 1]
            pred[group[starts]] += np.add.reduceat(
                p / self.var[ii, None], starts, axis=0
            )
        pred /= self.group_norm[:, None]
        pred -= pred.mean(axis=1)[:, None]
        return self.y - pred

    def bounds(self, n, scatter):
        length = self.e.length
        dm_bins = (
            self.c["max_dm"]
            * DISPERSION_SECONDS_MHZ2
            * self.e.coords.inverse_square_span
            / self.e.coords.dt
        )
        dm_bins = min(dm_bins, self.c["dm_duration_fraction"] * length)
        # Common-reference bounds are absolute numerical guards. Physical signal
        # bounds are imposed at a training-derived in-band pivot by optimizer.
        lo = [
            -600.0,
            -0.15 * length,
            np.log(self.c["sigma_min"]),
            -600.0,
            self.c.get("curvature_min", -150.0),
        ] * n + [-dm_bins]
        hi = [
            self.c.get("absolute_log_signal_bound", 200.0),
            1.12 * length,
            np.log(length * 0.6),
            600.0,
            self.c.get("curvature_max", 8.0),
        ] * n + [dm_bins]
        if scatter:
            lo.append(np.log(self.c["tau_min"]))
            hi.append(np.log(length))
        return (np.array(lo), np.array(hi))

    def component_seed(self, template):
        if template is None:
            i = int(np.argmax(gaussian_filter1d(self.profile, 1, mode="wrap" if self.c.get("periodic") else "reflect")))
            return [np.log(self.fluence_scale * 3), self.t[i], np.log(1.5), 0.0, 0.0]
        offset = (self.t-template.start) % self.e.length if self.c.get("periodic") else self.t-template.start
        active = (offset >= 0) & (offset < template.width)
        band = (self.group_labels >= template.first) & (
            self.group_labels < template.last
        )
        sigma = max(0.55, template.width / 2.5)
        arrival = float((template.start+np.mean(offset[active])) % self.e.length) if self.c.get("periodic") else np.mean(self.t[active])
        # Frequency shape is seeded from the band centre, then fitted.
        z = self.e.coords.z[self.reps[band]]
        curvature = (
            -min(8.0, 1 / max(0.35, float(np.ptp(z))) ** 2)
            if band.sum() < len(band) * 0.75
            else 0.0
        )
        slope = -2 * curvature * float(np.mean(z))
        height = max(
            self.noise_scale * 0.025,
            abs(template.score)
            / max(1.0, np.linalg.norm(self.group_norm[band]) * np.sqrt(active.sum())),
        )
        return [
            np.log(height * max(1.0, sigma * 2.5)) + curvature * float(np.mean(z)) ** 2,
            arrival,
            np.log(sigma),
            slope,
            curvature,
        ]

    def grouped_pulse(self, x, n, scatter, derivative=False, *, channels=None, t=None):
        """Evaluate all groups or a tile of representatives on a training grid."""
        phases = getattr(self, "group_phases", None)
        if channels is None:
            channels = self.reps
        elif phases is not None:
            phases = phases[:, self.lookup[channels]]
        if t is None:
            t = self.t
        if phases is None:
            return pulse(x, n, scatter, self.e.coords, channels, t, derivative)
        values = []
        gradients = []
        for phase in phases:
            value, gradient = _linear_pulse(x, n, scatter, self.e.coords, channels,
                                            t, derivative, group_offsets=phase)
            values.append(value)
            if derivative:
                gradients.append(gradient)
        return np.mean(values, axis=0), np.mean(gradients, axis=0) if derivative else None

    def evaluation(self, x, n, scatter, native, derivative):
        self.e.budget["evaluations"] += 1
        if native:
            self.e.budget["native_work"] += (
                len(self.indices) * len(self.t) * (n if derivative else 1)
            )
        if not native:
            p, j = self.grouped_pulse(x, n, scatter, derivative)
            p -= p.mean(axis=-1, keepdims=True)
            r = (self.y - p * self.group_norm[:, None]).ravel()
            if not derivative:
                return (float(r @ r), None, None)
            j -= j.mean(axis=-1, keepdims=True)
            j *= self.group_norm[:, None]
            j = j.reshape(len(x), -1)
            return (float(r @ r), j @ r, j @ j.T)
        loss, gradient, gram = (0.0, np.zeros(len(x)), np.zeros((len(x), len(x))))
        for ii in self.e.tiles(self.indices, len(x) if derivative else 1):
            p, j = pulse(x, n, scatter, self.e.coords, ii, self.t, derivative)
            p -= p.mean(axis=-1, keepdims=True)
            y = self.e.raw[np.ix_(ii, self.train)] - self.base[ii, None]
            r = ((y - p) * self.sqrt_weight[ii, None]).ravel()
            loss += float(r @ r)
            if derivative:
                j -= j.mean(axis=-1, keepdims=True)
                j *= self.sqrt_weight[ii, None]
                j = j.reshape(len(x), -1)
                gradient += j @ r
                gram += j @ j.T
        return (loss, gradient, gram)


def optimizer(data, n, scatter, native, seed, name, iterations, deadline, *, fixed_log_tau=None):
    """Damped native-compatible GN in emitting-band coordinates, with NNLS starts."""
    before = time.monotonic()
    lo, hi = data.bounds(n, scatter)
    if fixed_log_tau is not None:
        if not scatter or not np.isfinite(fixed_log_tau) or not lo[-1] <= fixed_log_tau <= hi[-1]:
            raise ValueError("Fixed scattering timescale must lie inside the existing bounds")
    settings = data.c
    pivots = training_pivots(data, np.asarray(seed), n, scatter)
    transform = pivot_matrix(len(seed), n, pivots)
    qlo, qhi = (lo.copy(), hi.copy())
    qlo[0 : 5 * n : 5] = np.log(data.fluence_scale) - settings["log_fluence_below"] - 10
    qhi[0 : 5 * n : 5] = min(
        settings.get("absolute_log_signal_bound", 200.0),
        np.log(data.fluence_scale)
        + np.log(data.e.length)
        + settings["log_fluence_above"],
    )
    qlo[3 : 5 * n : 5] = -settings.get("pivot_slope_bound", 80.0)
    qhi[3 : 5 * n : 5] = settings.get("pivot_slope_bound", 80.0)
    z = data.e.coords.z
    maximum_log_signal = float(qhi[0])

    def project(q):
        q = np.clip(q, qlo + 1e-09, qhi - 1e-09)
        if fixed_log_tau is not None:
            q[-1] = fixed_log_tau
        for i, zp in enumerate(pivots):
            zz = z - zp
            logs = q[5 * i] + q[5 * i + 3] * zz + q[5 * i + 4] * zz * zz
            q[5 * i] -= max(0.0, float(logs.max()) - maximum_log_signal)
        return q

    def exhausted():
        return (
            time.monotonic() > deadline
            or data.e.budget["native_work"] > settings["max_native_work"]
            or data.e.budget["evaluations"] >= settings["max_evaluations"]
        )

    if exhausted():
        raise Limit("Solve exceeded shared budget before any iterate")
    q = project(to_pivot(np.asarray(seed), n, pivots))
    x = from_pivot(q, n, pivots)
    initial = x.copy()
    initial_loss = data.evaluation(x, n, scatter, native, False)[0]
    amp_receipts = []
    # Every initial temporal/spectral geometry receives the same exact linear solve.
    ax, receipt = amplitude_solve(data, x, n, scatter, native)
    aq = project(to_pivot(ax, n, pivots))
    ax = from_pivot(aq, n, pivots)
    amp_loss = data.evaluation(ax, n, scatter, native, False)[0]
    receipt["constrained_loss"] = amp_loss
    amp_receipts.append(receipt)
    if amp_loss < initial_loss:
        x, q, loss = (ax, aq, amp_loss)
    else:
        loss = initial_loss
    calls, accepted, damping = (3, 0, settings["initial_damping"])
    message = "iteration_limit"
    for iteration in range(iterations):
        if exhausted():
            message = "wall_limit" if time.monotonic() > deadline else "work_limit"
            break
        loss, gradient, gram = data.evaluation(x, n, scatter, native, True)
        calls += 1
        gradient = transform.T @ gradient
        gram = transform.T @ gram @ transform
        scale = 1 / np.sqrt(np.maximum(np.diag(gram), 1e-12))
        active = (q - qlo <= 1e-08) & (gradient < 0) | (qhi - q <= 1e-08) & (
            gradient > 0
        )
        free = np.flatnonzero(~active)
        if fixed_log_tau is not None:
            free = free[free != len(q) - 1]
        g = gradient[free] * scale[free]
        if not len(g) or np.max(abs(g)) < settings["gradient_stop"]:
            message = "projected_gradient"
            break
        scaled = (gram * scale * scale[:, None])[np.ix_(free, free)]
        moved = False
        for attempt in range(settings["damping_attempts"]):
            if exhausted():
                message = "wall_limit" if time.monotonic() > deadline else "work_limit"
                break
            step = (
                np.linalg.solve(scaled + damping * np.eye(len(free)), g) * scale[free]
            )
            trialq = q.copy()
            trialq[free] += step
            trialq = project(trialq)
            trial = from_pivot(trialq, n, pivots)
            trial_loss = data.evaluation(trial, n, scatter, native, False)[0]
            calls += 1
            improvement = loss - trial_loss
            if improvement > 0:
                moved = True
                accepted += 1
                x, q, loss = (trial, trialq, trial_loss)
                damping = max(1e-06, damping * 0.35)
                if improvement < settings["step_loss_stop"]:
                    message = "small_training_gain"
                break
            damping = min(1000000000.0, damping * 8)
        if message != "iteration_limit":
            break
        if not moved:
            message = "stalled"
            break
    # A second separable solve closes remaining amplitude error after geometry
    # movement; keep the previous finite point if safety constraints worsen it.
    if accepted and not exhausted():
        ax, receipt = amplitude_solve(data, x, n, scatter, native)
        aq = project(to_pivot(ax, n, pivots))
        ax = from_pivot(aq, n, pivots)
        aloss = data.evaluation(ax, n, scatter, native, False)[0]
        calls += 2
        receipt["constrained_loss"] = aloss
        amp_receipts.append(receipt)
        if aloss < loss:
            x, q, loss = (ax, aq, aloss)
    if not np.isfinite(loss):
        raise Limit("No finite iterate")
    order = np.argsort(x[1 : 5 * n : 5], kind="stable")
    x = np.r_[x[: 5 * n].reshape(n, 5)[order].ravel(), x[5 * n :]]
    q = np.r_[q[: 5 * n].reshape(n, 5)[order].ravel(), q[5 * n :]]
    pivots = pivots[order]
    return {
        "name": name,
        "n": n,
        "scatter": scatter,
        "initial": initial.tolist(),
        "initial_objective": float(initial_loss),
        "x": x.tolist(),
        "loss": float(loss),
        "calls": calls,
        "accepted": accepted,
        "termination": message,
        "seconds": time.monotonic() - before,
        "active_bounds": np.flatnonzero(
            np.minimum(q - qlo, qhi - q) <= 0.002 * (qhi - qlo)
        ).tolist(),
        "bounds": [lo.tolist(), hi.tolist()],
        "pivot_bounds": [qlo.tolist(), qhi.tolist()],
        "pivot_z": pivots.tolist(),
        "maximum_in_band_log_fluence_bound": maximum_log_signal,
        "amplitude_solves": amp_receipts,
        "spectral_support": spectral_diagnostics(data, x, n, scatter),
    }
