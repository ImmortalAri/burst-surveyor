"""Backward selection of temporal pulses in the default bounded FRB model."""
import copy

import numpy as np

from .engine import Limit, optimizer
from .model import pulse, scattered_edge
from .native import _internal_components
from .objective import score
from .proposals import merge_closest, parameter_key
from .pulse_coverage import assess, catalogue, residual_degradation
from .scintillation import prediction, training_data


def _drop_weakest(data, row):
    """Rank terms by their signal energy inside the observed band and time window."""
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


def _training_scaled(data, row, channels, train, observation):
    """Shrink noisy channel scales toward the local bandpass fitted on train."""
    model = prediction(data, row, channels)
    model -= model[:, train].mean(axis=1, keepdims=True)
    h = model[:, train]
    variance = data.var[channels]
    cross = np.sum(h*observation[:, train], axis=1) / variance
    energy = np.sum(h*h, axis=1) / variance
    local = max(0., (cross.sum()+1.) / (energy.sum()+1.))
    scale = (cross+local) / (energy+1.)
    return model[:, ~train] * np.maximum(0, scale[:, None])


def _predictive_check(data, train, original, reduced, standard_errors, floor):
    """Compare time profiles on held bins after fitting both bandpasses on train."""
    loss_difference = difference_energy = gain = 0.
    labels = data.indices // data.c["temporal_selection"]["spectral_pool_channels"]
    for ii in np.split(data.indices, np.flatnonzero(np.diff(labels))+1):
        y = data.e.raw[ii].astype(float)
        y -= y[:, train].mean(axis=1, keepdims=True)
        old = _training_scaled(data, original, ii, train, y)
        new = _training_scaled(data, reduced, ii, train, y)
        delta = old-new
        held = y[:, ~train]
        var = data.var[ii, None]
        loss_difference += float(np.sum(delta*(2*held-new-old)/var))
        difference_energy += float(np.sum(delta**2/var))
        gain += float(np.sum(new*(2*held-new)/var))
    inflation = np.prod([(1+r)/(1-r) for r in (data.rho, data.rho_freq)])
    se = 2*np.sqrt(difference_energy*inflation)
    allowance = max(floor, standard_errors*se)
    if not np.isfinite([gain, loss_difference, se]).all():
        raise ValueError("Nonfinite held-time prediction comparison")
    passed = bool(gain > 0 and loss_difference <= allowance)
    return dict(passed=passed, held_gain=gain, excess_loss=loss_difference,
                paired_noise_se=float(se), standard_errors=standard_errors, allowance=float(allowance))


def _fit(data, seed, name, iterations):
    return optimizer(data, seed["n"], seed["scatter"], False, np.asarray(seed["x"]),
                     name, iterations, float("inf"))


def _supported_pairs(data, row):
    """Find separated cores whose distinct time profiles recur in both channel folds."""
    n = row["n"]
    x = np.asarray(row["x"])
    parts = x[:5*n].reshape(n, 5)
    energy = np.zeros((2, n))
    cross = np.zeros_like(energy)
    for fold, channels in enumerate((data.indices[::2], data.indices[1::2])):
        for ii in data.e.tiles(channels, n):
            h = _internal_components(x, n, row["scatter"], data.e.coords, ii, data.t, pulse)
            h -= h.mean(axis=1, keepdims=True)
            others = h.sum(axis=2, keepdims=True) - h
            # Remove the projection onto the other pulses in each channel. Two
            # copies of the same time profile contribute no independent energy.
            denom = np.sum(others**2, axis=1)
            coeff = np.divide(np.sum(h*others, axis=1), denom,
                              out=np.zeros_like(denom), where=denom > 1e-100)
            h -= others*coeff[:, None, :]
            y = data.e.raw[ii] - data.base[ii, None]
            energy[fold] += np.einsum("ctn,ctn,c->n", h, h, 1/data.var[ii])
            cross[fold] += np.einsum("ct,ctn,c->n", y, h, 1/data.var[ii])
    norm = np.sqrt(energy)
    observed = np.divide(cross, norm, out=np.zeros_like(cross), where=norm > 1e-10)
    support = np.minimum(norm, observed)
    if not np.isfinite(support).all():
        raise ValueError("Nonfinite component support")
    policy = data.c["temporal_selection"]
    strong = np.flatnonzero((support.min(axis=0) >= policy["fold_snr"]) &
                            (np.linalg.norm(support, axis=0) >= policy["joint_snr"]))
    i, j = np.triu_indices(len(strong), 1)
    i, j = strong[i], strong[j]
    width = np.exp(parts[:, 2])
    distance = abs(parts[i, 1]-parts[j, 1])
    resolution = np.hypot(width[i], width[j])
    separated = distance >= np.maximum(1., resolution)
    partial = ~separated & (distance >= np.maximum(1., data.c["refinement_overlap_width"]*resolution))
    return dict(pairs=np.column_stack((i[separated], j[separated])).tolist(),
                partial_pairs=np.column_stack((i[partial], j[partial])).tolist(),
                fold_snr=support.tolist())


def _peak_bins(row):
    """Locate each bin-integrated maximum at 600 MHz, including the scattering tail."""
    x = np.asarray(row["x"])
    parts = x[:5*row["n"]].reshape(-1, 5)
    if not row["scatter"]:
        return np.rint(parts[:, 1])
    tau = np.exp(x[-1])
    peaks = []
    for arrival, log_sigma in parts[:, 1:3]:
        # The convolved profile is unimodal. Its maximum lies between the
        # Gaussian centre and the scattered mean, up to rounding to a bin.
        left, right = int(np.floor(arrival))-1, int(np.ceil(arrival+tau))+1
        sigma = np.exp(log_sigma)
        while left < right:
            mid = (left+right)//2
            edges = mid + np.array([-.5, .5, 1.5]) - arrival
            height, following = np.diff(scattered_edge(edges, sigma, tau)[0])
            if following > height:
                left = mid+1
            else:
                right = mid
        peaks.append(left)
    return np.asarray(peaks)


def _charge(data, native_work):
    # Direct prediction/score passes use the same deterministic budget as the optimizer.
    if data.e.budget["native_work"] + native_work > data.c["max_native_work"]:
        raise Limit("temporal comparison work limit")
    data.e.budget["native_work"] += native_work


def reduce_pulses(data, rows, original):
    policy = data.c["temporal_selection"]
    train = np.arange(data.e.length) % 6 < 4
    checks = []
    review = dict(initial_count=original["n"], selected_count=original["n"], trials=checks,
                  policy=policy, training_bins=int(train.sum()), held_bins=int((~train).sum()))
    if train.sum() < data.c["min_train"] or (~train).sum() < 6:
        return original, dict(review, status="insufficient_time_bins")

    # Use event-local limits for this pass and keep accumulating the event's work.
    d = copy.copy(data)
    d.c = dict(data.c, max_evaluations=data.e.budget["evaluations"]+policy["max_evaluations"],
               max_native_work=data.e.budget["native_work"]+policy["max_native_work"])
    cells = len(d.indices)*d.e.length
    existing = {}
    for row in rows:
        if row["n"] < original["n"]:
            key = (row["n"], row["scatter"])
            if key not in existing or row["gain"] > existing[key]["gain"]:
                existing[key] = row
    seeds = {}
    merged = dropped = original
    for n in range(original["n"]-1, 0, -1):
        merged = merge_closest(merged)
        dropped = _drop_weakest(d, dropped)
        seeds[n] = {parameter_key(seed): seed for seed in (merged, dropped)}
    td = training_data(d, train)
    features = trained_original = supported = None
    original_peaks = _peak_bins(original)
    original_widths = np.exp(original["x"][2:5*original["n"]:5])
    try:
        for n in range(1, original["n"]):
            candidates = [row for (count, _), row in existing.items() if count == n]
            for seed in seeds[n].values():
                name = f"temporal_{n}_{seed['name']}"
                try:
                    fitted = _fit(d, seed, name, policy["iterations"])
                    _charge(d, cells*n)
                    fitted["gain"], fitted["rms_gain"], fitted["energy"] = score(d, fitted)
                    if not np.isfinite([fitted[k] for k in ("gain", "rms_gain", "energy")]).all():
                        raise ValueError("Nonfinite reduced fit")
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    checks.append(dict(name=name, n=n, reason=str(exc)))
                    continue
                rows.append(fitted)
                candidates.append(fitted)
            for row in sorted(candidates, key=lambda r: (-r["gain"], -r["rms_gain"], r["name"])):
                check = dict(name=row["name"], n=n)
                checks.append(check)
                if any(row[k] <= 0 or row[k] < policy["retained_gain"]*original[k]
                       for k in ("gain", "rms_gain")):
                    check["reason"] = "native_gain_loss"
                    continue
                if supported is None:
                    _charge(d, cells*original["n"])
                    supported = _supported_pairs(d, original)
                    review["supported_cores"] = supported
                offsets = abs(original_peaks[:, None]-_peak_bins(row))
                closest = np.argmin(offsets, axis=1)
                new_widths = np.exp(row["x"][2:5*n:5])
                tolerance = np.maximum(2., np.hypot(original_widths, new_widths[closest]))
                displaced = offsets.min(axis=1) > tolerance
                if any(closest[i] == closest[j] or displaced[i] or displaced[j] for i, j in supported["pairs"]):
                    check["reason"] = "lost_supported_arrival"
                    continue
                if features is None:
                    features = catalogue(d)
                _charge(d, cells*(original["n"]+n)*3)
                coverage = assess(d, row, features)
                if not coverage["passed"]:
                    check.update(reason="missing_peak", missing_bins=[f["time_bin"] for f in coverage["missing"]])
                    continue
                guard = residual_degradation(d, original, row)
                if not guard["passed"]:
                    check.update(reason="replicated_residual", residual=guard)
                    continue
                if trained_original is None:
                    trained_original = _fit(td, original, "training_original", policy["iterations"])
                trained = _fit(td, row, "training_reduced", policy["iterations"])
                _charge(d, cells*(original["n"]+n))
                partial = any(closest[i] == closest[j] for i, j in supported["partial_pairs"])
                errors = policy["partial_pair_standard_errors"] if partial else policy["standard_errors"]
                comparison = _predictive_check(d, train, trained_original, trained, errors, policy["validation_floor"])
                check["validation"] = comparison
                if comparison["passed"]:
                    check["reason"] = "selected"
                    return row, dict(review, status="reduced", selected_count=n, parent=original)
                check["reason"] = "held_time_loss"
    except (Limit, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return original, dict(review, status="retained", reason=str(exc))
    return original, dict(review, status="retained")
