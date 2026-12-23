"""Raw-derived channel masks, noise weights and native reconstruction gain."""

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter1d

from .channel_mask import screen_mask_neighbors, valid_channels
from .engine import Data, Event, InputError
from .model import pulse


def _noise_estimate(raw, channels=None, *, periodic=False):
    good = valid_channels(raw)
    if channels is not None:
        mask = np.zeros(len(raw), bool)
        mask[channels] = True
        good &= mask
    ids = np.flatnonzero(good)
    if len(ids) < 6:
        raise InputError("Fewer than six usable channels")
    profile = np.zeros(raw.shape[1])
    for ii in np.array_split(ids, max(1, int(np.ceil(len(ids) / 32)))):
        y = raw[ii].astype(float)
        profile += (y - np.median(y, axis=1, keepdims=True)).sum(axis=0)
    profile /= len(ids)
    smooth = gaussian_filter1d(profile, max(1, len(profile) / 700), mode="wrap" if periodic else "reflect")
    mid = np.median(smooth)
    mad = 1.4826 * np.median(abs(smooth - mid))
    signal = smooth > mid + max(3 * mad, 0.08 * (smooth.max() - mid))
    radius = max(2, len(profile) // 60)
    if periodic:
        signal = binary_dilation(np.tile(signal, 3), iterations=radius)[len(profile):2*len(profile)]
    else:
        signal = binary_dilation(signal, iterations=radius)
    off = np.flatnonzero(~signal)
    uncertain = len(off) < 16
    if uncertain:
        off = np.sort(np.argsort(smooth, kind="stable")[: max(4, len(profile) // 5)])
    var = np.full(len(raw), np.nan)
    rms = var.copy()
    for ii in np.array_split(ids, max(1, int(np.ceil(len(ids) / 32)))):
        var[ii] = np.var(raw[np.ix_(ii, off)], axis=1, ddof=1, dtype=float)
        # Alternate weighting includes the pulse but removes the fitted
        # constant channel intercept. Every observed bin contributes.
        rms[ii] = np.var(raw[ii], axis=1, dtype=float)
    if not np.isfinite(var[ids]).all() or not np.isfinite(rms[ids]).all():
        raise InputError("Nonfinite channel noise")
    positive = var[ids][var[ids] > 0]
    if not len(positive) or np.any(rms[ids] <= 0):
        raise InputError("Cannot estimate positive channel noise")
    pool = np.median(positive)
    shrink = len(off) / (len(off) + 20)
    var[ids] = np.maximum(shrink * var[ids] + (1 - shrink) * pool, pool * 0.0001)
    rms[ids] = np.maximum(rms[ids], np.median(rms[ids]) * 0.0001)
    return (ids, var, rms, off, uncertain)


def reporting_noise(raw, channels=None, *, return_audit=False, periodic=False):
    initial = _noise_estimate(raw, periodic=periodic)
    extra, audit = screen_mask_neighbors(raw, initial[3], uncertain=initial[4])
    ids = np.setdiff1d(initial[0], extra, assume_unique=True)
    if channels is not None:
        ids = np.intersect1d(ids, channels)
    result = _noise_estimate(raw, ids, periodic=periodic) if len(extra) or channels is not None else initial
    return (*result, audit) if return_audit else result


class ReconstructionData(Data):
    def __init__(self, event, channels=None):
        from .circular import phase_origin
        periodic = bool(event.config.get("periodic"))
        origin = phase_origin(event.raw) if periodic else 0
        original = event
        if origin:
            event = Event(np.roll(event.raw, -origin, axis=1), event.grid, event.config)
            event.budget = original.budget
        ids, var, self.rms_var, off, self.noise_uncertain, self.channel_screening = reporting_noise(
            event.raw, channels, return_audit=True, periodic=periodic
        )
        super().__init__(event, ids, var, off)
        self.e = original
        if origin:
            for key in ('y', 'profile', 'noise_time'):
                setattr(self, key, np.roll(getattr(self, key), origin, axis=-1))
        self.phase_origin_bins = origin
        if periodic:
            self.channel_screening = dict(self.channel_screening, phase_origin_bins=origin,
                coordinate_system="canonical circular phase for screening; native phase for pixels")

        offsets = getattr(event.coords, "channel_time_offset_bins", None)
        if offsets is not None and np.any(offsets):
            # The coarse objective fits grouped pixels. Average four equal-weight
            # phase quantiles per group before comparing to its observed profile.
            self.group_phases = np.empty((4, len(self.groups)))
            for k, channels in enumerate(self.groups):
                sorted_channels = channels[np.argsort(offsets[channels])]
                weights = 1 / var[sorted_channels]
                cdf = (np.cumsum(weights) - 0.5 * weights) / weights.sum()
                self.group_phases[:, k] = np.interp(
                    [0.125, 0.375, 0.625, 0.875], cdf, offsets[sorted_channels])


def predict(d, r, ii):
    if r.get('model') == 'channel-amplitudes-v1':
        from .scintillation import prediction
        return prediction(d, r, ii)
    return pulse(np.asarray(r["x"]), r["n"], r["scatter"], d.e.coords, ii, d.t)[0]


def score(d, r):
    gain = rms_gain = energy = 0.0
    for ii in d.e.tiles(d.indices):
        p = predict(d, r, ii)
        p -= p.mean(axis=1, keepdims=True)
        y = d.e.raw[ii] - d.base[ii, None]
        term = p * (2 * y - p)
        gain += float(np.sum(term / d.var[ii, None]))
        rms_gain += float(np.sum(term / d.rms_var[ii, None]))
        energy += float(np.sum(p * p / d.var[ii, None]))
    return (gain, rms_gain, energy)


def choose(rows, c):
    # Common native gain only. Prefer fewest parameters within practical tolerance.
    def utility(r):
        return r["gain"] - c["selection_penalty"] * (5 * r["n"] + int(r["scatter"]))

    best = max(rows, key=utility)
    credible = [
        r
        for r in rows
        if utility(r)
        >= utility(best)
        - max(c["selection_floor"], c["selection_fraction"] * max(0, best["gain"]))
    ]
    return min(
        credible, key=lambda r: (5 * r["n"] + int(r["scatter"]), -r["gain"], r["name"])
    )
