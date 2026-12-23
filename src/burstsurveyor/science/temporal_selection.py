"""Compare temporal shapes at the same spectral resolution.

The discovery and geometry fits use the whole observation. Only the local
amplitudes are cross-fitted. This is conditional model selection.
"""
import copy

import numpy as np

from .engine import Limit, optimizer
from .amplitudes import nonnegative_scales
from .objective import score
from .native import reduction_guard
from .proposals import merge_closest, parameter_key, unscattered_seed
from .scintillation import Objective, optimize, shapes


def _drop_weakest(data, row):
    """Remove the smallest in-window signal energy, independent of reference fluence."""
    n = row["n"]
    x = np.asarray(row["x"])
    parts = x[:5*n].reshape(n, 5)
    energy = []
    for part in parts:
        p, _ = data.grouped_pulse(np.r_[part, x[5*n:]], 1, row["scatter"])
        p -= p.mean(axis=1, keepdims=True)
        energy.append(np.sum((data.group_norm[:, None]*p)**2))
    keep = np.delete(parts, np.argmin(energy), axis=0)
    return dict(n=n-1, scatter=row["scatter"], name="drop_weakest",
                x=np.r_[keep.ravel(), x[5*n:]].tolist())


def _charge(data, work):
    if data.e.budget["native_work"] + work > data.c["max_native_work"]:
        raise Limit("temporal comparison work limit")
    data.e.budget["native_work"] += work


def _blocked(data):
    # Keep interleaving when no native lag-one dependence is apparent.
    # Two white-noise scales are a switch for the fold layout only.
    pairs = np.count_nonzero(np.diff(data.indices)==1) * np.count_nonzero(data.noise_time)
    return bool(data.rho_channel * np.sqrt(pairs) > 2)


def _folds(band, blocked):
    """Use balanced blocks to reduce leakage between neighboring channels."""
    if not blocked or len(band) < 8:
        return band[::2], band[1::2]
    # Short end blocks keep a linear spectral slope represented in both folds.
    blocks = max(1, round(len(band)/8))
    phase = (np.arange(len(band)) + .5)*blocks/len(band)
    outer = abs(phase - np.floor(phase) - .5) >= .25
    return band[outer], band[~outer]


def _profile(data, row, bands):
    """Fit within each band and evaluate on the other channels, then swap."""
    n = row["n"]
    x = np.asarray(row["x"])
    size = len(data.indices)
    _charge(data, n*size*len(data.t))
    gram = np.empty((size, n, n))
    rhs = np.empty((size, n))
    for pos in data.e.tiles(np.arange(size), n):
        ii = data.indices[pos]
        h, _ = shapes(x, n, row["scatter"], data.e.coords, ii, data.t)
        h -= h.mean(axis=1, keepdims=True)
        y = data.e.raw[ii]-data.base[ii, None]
        gram[pos] = np.einsum("cti,ctj->cij", h, h)/data.var[ii, None, None]
        rhs[pos] = np.einsum("cti,ct->ci", h, y)/data.var[ii, None]
    cross = np.empty_like(rhs)
    blocked = _blocked(data)
    for band in bands:
        left, right = _folds(band, blocked)
        for train, test in ((left, right), (right, left)):
            g, r = gram[train].sum(axis=0), rhs[train].sum(axis=0)
            if n == 1:
                cross[test] = max(0., r[0]/g[0,0]) if g[0,0] > 1e-200 else 0.
            else:
                cross[test] = nonnegative_scales(g, r)
    gain = float(np.sum(cross*(2*rhs-np.einsum("cij,cj->ci", gram, cross))))
    if not np.isfinite(gain) or not np.isfinite(cross).all():
        raise ValueError("nonfinite profiled spectrum")
    return gain, cross


def _comparison(data, original, old_cross, row, cross):
    """Paired loss scale for fixed predictions, with approximate noise inflation."""
    distance = 0.
    _charge(data, (original["n"]+row["n"])*len(data.indices)*len(data.t))
    for pos in data.e.tiles(np.arange(len(data.indices)), original["n"]+row["n"]):
        ii = data.indices[pos]
        def render(r, amp):
            h, _ = shapes(np.asarray(r["x"]), r["n"], r["scatter"], data.e.coords, ii, data.t)
            return np.einsum("ctn,cn->ct", h, amp[pos])
        delta = render(original, old_cross) - render(row, cross)
        delta -= delta.mean(axis=1, keepdims=True)
        distance += np.sum(delta**2/data.var[ii, None])
    inflation = np.prod([(1+r)/(1-r) for r in (data.rho, max(data.rho_freq, data.rho_channel))])
    if not np.isfinite(distance):
        raise ValueError("nonfinite temporal contrast")
    return float(2*np.sqrt(distance*inflation))


def _rank_geometry(data, seeds, bands, trials):
    """Screen warm starts with flexible spectra, including both tail choices."""
    ranked = []
    for seed in seeds.values():
        n, tail = seed["n"], seed["scatter"]
        name = f"temporal_{n}_{seed['name']}"
        try:
            # Use the same inexpensive grouped view as discovery for warm starts.
            start = dict(n=n, scatter=tail, name=name, x=seed["x"])
            row = optimize(data, start, data.train, native=False, iterations=4,
                           deadline=float("inf"), step_loss_stop=data.c["step_loss_stop"])
            gain, cross = _profile(data, row, bands)
        except Limit:
            raise
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            trials.append(dict(name=name, n=n, reason=str(exc)))
            continue
        utility = gain - data.c["selection_penalty"] * int(tail)
        ranked.append((utility, gain, row, cross, start))
    if ranked:
        _, gain, row, cross, start = max(ranked, key=lambda r: r[0])
        gains = {r["name"]: held for _, held, r, _, _ in ranked}
        return gain, row, cross, start, gains


def _spectrum(data, row, start, bands, check):
    """Compare smooth, band-pooled and independent spectra before native polish."""
    n, tail, size = row["n"], row["scatter"], len(data.indices)
    x = np.asarray(row["x"])
    # Restore the seed's spectral parameters for the smooth competitor only.
    initial = np.asarray(start["x"]).copy()
    initial[1:5*n:5] = x[1:5*n:5]
    initial[2:5*n:5] = x[2:5*n:5]
    initial[5*n:] = x[5*n:]
    smooth = optimizer(data, n, tail, False, initial, row["name"],
                       data.c["temporal_selection"]["iterations"], float("inf"))
    _charge(data, n*size*len(data.t))
    null = sum(np.sum((data.e.raw[ii]-data.base[ii, None])**2/data.var[ii, None])
               for ii in data.e.tiles(data.indices))
    gains = {"smooth": score(data, smooth)[0]}
    for label, count in (("pooled", len(bands)), ("channel", None)):
        model = Objective(data, data.train, native=True, band_count=count)
        gains[label] = float(null-model.evaluate(x, n, tail)[0])
    costs = dict(smooth=6*n, pooled=2*n*len(bands), channel=2*n*size)
    if not np.isfinite(list(gains.values())).all():
        raise ValueError("nonfinite spectral comparison")
    choice = max(gains, key=lambda key: gains[key]-costs[key])
    check.update(spectral_gains=gains, spectral_costs=costs, spectrum=choice)
    if choice == "smooth":
        fit = optimizer(data, n, tail, True, np.array(smooth["x"]), row["name"], 3, float("inf"))
    else:
        seed = dict(n=n, scatter=tail, x=row["x"], name=choice+"_"+row["name"])
        if choice == "pooled":
            seed["band_count"] = len(bands)
        fit = optimize(data, seed, data.train, native=True, iterations=8,
                       deadline=float("inf"), step_loss_stop=data.c["step_loss_stop"])
    _charge(data, n*size*len(data.t))
    fit["gain"], fit["rms_gain"], fit["energy"] = score(data, fit)
    if not np.isfinite([fit[k] for k in ("gain", "rms_gain", "energy")]).all():
        raise ValueError("nonfinite reduced fit")
    return fit


def reduce_pulses(data, rows, original):
    """Find the smallest tested geometry competitive with the forward fit."""
    policy = data.c["temporal_selection"]
    size = len(data.indices)
    bands = np.array_split(np.arange(size), min(int(np.sqrt(size)), data.c["frequency_groups"]))
    trials = []
    # Reserve at least 64 single-shape passes (one comparison and a native polish).
    work = max(policy["max_native_work"], 64*size*len(data.t))
    review = dict(initial_count=original["n"], selected_count=original["n"], trials=trials,
                  policy=policy, bands=len(bands), geometry_uses_full_data=True,
                  max_native_work=work, rho_channel=data.rho_channel,
                  blocked_folds=_blocked(data))
    d = copy.copy(data)
    d.c = dict(data.c, max_evaluations=data.e.budget["evaluations"]+policy["max_evaluations"],
               max_native_work=data.e.budget["native_work"]+work)
    seeds = {}
    merged = dropped = original
    for n in range(original["n"]-1, 0, -1):
        merged = merge_closest(merged)
        dropped = _drop_weakest(d, dropped)
        starts = [merged, dropped]
        for seed in (merged, dropped):
            if seed["scatter"]:
                starts.append(dict(unscattered_seed(seed), name=seed["name"]+"_null"))
        for tail in (False, True):
            previous = [r for r in rows if r["n"] == n and r["scatter"] == tail]
            if previous:
                starts.append(max(previous, key=lambda r: r["gain"]))
        seeds[n] = {parameter_key(s): s for s in starts}
    try:
        reference, old_cross = _profile(d, original, bands)
        review["reference_gain"] = reference
        for n in range(1, original["n"]):
            best = _rank_geometry(d, seeds[n], bands, trials)
            if best is None:
                continue
            gain, row, cross, start, gains = best
            se = _comparison(d, original, old_cross, row, cross)
            check = dict(name=row["name"], n=n, held_gain=gain, excess_loss=reference-gain,
                         paired_noise_se=se, scatter=row["scatter"], candidate_gains=gains)
            trials.append(check)
            if gain <= 0 or reference - gain > policy["standard_errors"]*se:
                check["reason"] = "profile_loss"
                continue
            fit = _spectrum(d, row, start, bands, check)
            # Recheck geometry after refitting and try the next count on a veto.
            gain, cross = _profile(d, fit, bands)
            se = _comparison(d, original, old_cross, fit, cross)
            check.update(final_excess_loss=reference-gain, final_noise_se=se)
            if gain <= 0 or reference - gain > policy["standard_errors"]*se:
                check["reason"] = "refit_profile_loss"
                continue
            guard = reduction_guard(d, original, fit)
            if not guard["passed"]:
                check.update(reason="native_guard", gains_pass=guard["gains_pass"],
                             coverage_pass=guard["coverage"]["passed"],
                             residual_pass=guard["residual"]["passed"])
                continue
            rows.append(fit)
            check.update(reason="selected", spectral_model=fit.get("model", "smooth"))
            return fit, dict(review, status="reduced", selected_count=n, parent=original)
    except (Limit, ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return original, dict(review, status="incomplete", reason=str(exc))
    return original, dict(review, status="retained")
