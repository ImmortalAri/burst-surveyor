"""Compare temporal shapes at the same spectral resolution.

The discovery and geometry fits use the whole observation. Only the local
amplitudes are cross-fitted. This is conditional model selection.
"""
import copy

import numpy as np

from .engine import Limit, optimizer
from .amplitudes import nonnegative_scales
from .objective import choose, score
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


def _profile(data, row, bands):
    """Fit each band on alternating channels and score on their complements."""
    n = row["n"]
    x = np.asarray(row["x"])
    _charge(data, n*len(data.indices)*len(data.t))
    cross = np.empty((len(data.indices), n))
    gain = 0.
    for band in bands:
        gram = np.zeros((2, n, n))
        rhs = np.zeros((2, n))
        for fold in range(2):
            for pos in data.e.tiles(band[fold::2], n):
                ii = data.indices[pos]
                h, _ = shapes(x, n, row["scatter"], data.e.coords, ii, data.t)
                h -= h.mean(axis=1, keepdims=True)
                weight = data.sqrt_weight[ii, None]
                design = (h*weight[:, :, None]).reshape(-1, n)
                target = (data.e.raw[ii]-data.base[ii, None])*weight
                gram[fold] += design.T @ design
                rhs[fold] += design.T @ target.ravel()
        for fold in range(2):
            a = nonnegative_scales(gram[1-fold], rhs[1-fold])
            cross[band[fold::2]] = a
            gain += a @ (2*rhs[fold]-gram[fold] @ a)
    if not np.isfinite(gain) or not np.isfinite(cross).all():
        raise ValueError("nonfinite profiled spectrum")
    return float(gain), cross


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
    inflation = np.prod([(1+r)/(1-r) for r in (data.rho, data.rho_freq)])
    if not np.isfinite(distance):
        raise ValueError("nonfinite temporal contrast")
    return float(2*np.sqrt(distance*inflation))


def _spectrum(data, row, check):
    """Compare the smooth and free spectra at the same pulse geometry."""
    n = row["n"]
    objective = Objective(data, data.train, native=True)
    smooth = row["gain"]
    loss = objective.evaluate(np.asarray(row["x"]), n, row["scatter"])[0]
    null = 0.
    for ii in data.e.tiles(data.indices):
        null += np.sum((data.e.raw[ii]-data.base[ii, None])**2/data.var[ii, None])
    # Conservative AIC-style cost, counting every channel coefficient,
    # even one at zero. This controls spectral flexibility, not pulse count.
    gain = float(null-loss-smooth)
    cost = 2*n*len(data.indices)
    if not np.isfinite(gain):
        raise ValueError("nonfinite channel gain")
    check.update(channel_gain=gain, channel_cost=cost)
    if gain <= cost:
        return row
    seed = dict(n=n, scatter=row["scatter"], x=row["x"], name="profiled_"+row["name"])
    profiled = optimize(data, seed, data.train, native=True, iterations=4, deadline=float("inf"))
    _charge(data, n*len(data.indices)*len(data.t))
    profiled["gain"], profiled["rms_gain"], profiled["energy"] = score(data, profiled)
    if not np.isfinite([profiled[k] for k in ("gain", "rms_gain", "energy")]).all():
        raise ValueError("nonfinite profiled fit")
    return profiled


def reduce_pulses(data, rows, original):
    """Find the smallest tested geometry competitive with the forward fit."""
    policy = data.c["temporal_selection"]
    trials = []
    size = len(data.indices)
    bands = np.array_split(np.arange(size), min(int(np.sqrt(size)), data.c["frequency_groups"]))
    review = dict(initial_count=original["n"], selected_count=original["n"], trials=trials,
                  policy=policy, bands=len(bands), geometry_uses_full_data=True)
    d = copy.copy(data)
    d.c = dict(data.c, max_evaluations=data.e.budget["evaluations"]+policy["max_evaluations"],
               max_native_work=data.e.budget["native_work"]+policy["max_native_work"])
    seeds = {}
    merged = dropped = original
    for n in range(original["n"]-1, 0, -1):
        merged = merge_closest(merged)
        dropped = _drop_weakest(d, dropped)
        seeds[n] = {parameter_key(seed): seed for seed in (merged, dropped)}
    try:
        reference, old_cross = _profile(d, original, bands)
        review["reference_gain"] = reference
        for n in range(1, original["n"]):
            candidates = [r for r in rows if r["n"] == n]
            # A merge can inherit a tail from its parent. Give zero
            # scattering the same opportunity as in the forward search.
            if original["scatter"] and not any(not r["scatter"] for r in candidates):
                zero = unscattered_seed(next(iter(seeds[n].values())))
                seeds[n][parameter_key(zero)] = zero
            for seed in seeds[n].values():
                name = f"temporal_{n}_{seed['name']}"
                try:
                    fitted = optimizer(d, n, seed["scatter"], False, np.asarray(seed["x"]),
                                       name, policy["iterations"], float("inf"))
                    _charge(d, n*size*len(d.t))
                    fitted["gain"], fitted["rms_gain"], fitted["energy"] = score(d, fitted)
                    if not np.isfinite([fitted[k] for k in ("gain", "rms_gain", "energy")]).all():
                        raise ValueError("nonfinite reduced fit")
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    trials.append(dict(name=name, n=n, reason=str(exc)))
                    continue
                rows.append(fitted)
                candidates.append(fitted)
            if not candidates:
                continue
            row = choose(candidates, d.c)
            gain, cross = _profile(d, row, bands)
            se = _comparison(d, original, old_cross, row, cross)
            excess = reference - gain
            check = dict(name=row["name"], n=n, held_gain=gain, excess_loss=excess, paired_noise_se=se)
            trials.append(check)
            if gain <= 0 or excess > policy["standard_errors"]*se:
                check["reason"] = "profile_loss"
                continue
            row = _spectrum(d, row, check)
            if "channel_amplitudes" in row:
                rows.append(row)
            check.update(reason="selected", spectral_model=row.get("model", "smooth"))
            return row, dict(review, status="reduced", selected_count=n, parent=original)
    except (Limit, ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return original, dict(review, status="incomplete", reason=str(exc))
    return original, dict(review, status="retained")
