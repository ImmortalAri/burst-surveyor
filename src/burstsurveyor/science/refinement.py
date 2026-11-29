"""Compare bounded FRB candidates on their common native pixels."""

from itertools import groupby

import numpy as np
from scipy.optimize import linear_sum_assignment

from .proposals import choose_single_ceiling, parameter_key, simplicity_tolerance


def resolve_refinement(mode, penalized_refinement):
    if penalized_refinement is None:
        return mode == "bounded"
    if not isinstance(penalized_refinement, bool):
        raise ValueError("penalized_refinement must be a boolean")
    if penalized_refinement and mode != "bounded":
        raise ValueError("Penalized refinement requires bounded mode")
    return penalized_refinement


def noise_units(data):
    """Estimate the gain from fitting one noise degree of freedom under each weighting."""
    off = data.y[:, data.noise_time]
    primary = 1.0
    if off.shape[1] >= 2:
        grouped_variance = np.var(off, axis=1, ddof=1, dtype=float)
        finite = grouped_variance[np.isfinite(grouped_variance)]
        if finite.size:
            primary = max(1.0, float(np.median(finite)))

    # The time correlation uses adjacent off-burst bins on the original grid.
    # An AR(1) factor approximates each time and frequency correlation.
    for rho in (data.rho, data.rho_freq):
        rho = float(np.clip(rho, 0.0, 0.8)) if np.isfinite(rho) else 0.0
        primary *= (1 + rho) / (1 - rho)
    variance = data.var[data.indices]
    alternate = data.rms_var[data.indices]
    valid = np.isfinite(variance) & (variance > 0) & np.isfinite(alternate) & (alternate > 0)
    with np.errstate(over="ignore", under="ignore"):
        ratios = variance[valid] / alternate[valid]
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    ratio = float(np.mean(ratios)) if ratios.size else 1.0
    return primary, primary * ratio


def minimum_weight_arrival_pairing(left, right):
    """Match the shorter arrival list to the longer, minimizing total time offset."""
    offsets = np.abs(np.asarray(left, dtype=float)[:, None] - np.asarray(right, dtype=float))
    left_indices, right_indices = linear_sum_assignment(offsets)
    return [(int(i), int(j), float(offsets[i, j])) for i, j in zip(left_indices, right_indices)]


def added_overlap(candidate, incumbent, config):
    """Does an added component coincide with another arrival at 600 MHz?"""
    if candidate["n"] <= incumbent["n"]:
        return False
    components = np.asarray(candidate["x"][:5 * candidate["n"]], dtype=float).reshape(-1, 5)
    times = components[:, 1]
    old_times = np.asarray(incumbent["x"][1:5 * incumbent["n"]:5])
    matched = [j for _, j, _ in minimum_weight_arrival_pairing(old_times, times)]
    separation = abs(times[:, None] - times)
    widths = np.exp(components[:, 2])
    threshold = config["refinement_overlap_width"] * np.hypot(widths[:, None], widths)
    if candidate["scatter"]:
        threshold = np.maximum(threshold, config["refinement_overlap_tail"] * np.exp(candidate["x"][-1]))
    np.fill_diagonal(separation, np.inf)
    added = np.ones(len(times), dtype=bool)
    added[matched] = False
    return bool(np.any(separation[added] < threshold[added]))


def _parameters(row):
    return 5 * row["n"] + int(row["scatter"])


def _passes(row, base, config, units):
    delta_k = _parameters(row) - _parameters(base)
    multiplier = 1.0
    if delta_k > 0 and added_overlap(row, base, config):
        multiplier = config["refinement_overlap_multiplier"]
    for key, unit in zip(("gain", "rms_gain"), units):
        gain = row[key]
        change = gain - base[key]
        if not np.isfinite(change) or change < 0:
            return False
        if delta_k == 0 and change <= simplicity_tolerance(gain):
            return False
        if delta_k > 0:
            hurdle = multiplier * max(config["refinement_penalty"] * unit * delta_k,
                                      config["refinement_fraction"] * max(0.0, base[key]))
            if change <= hurdle:
                return False
    return True


def select(rows, incumbent, config, units):
    if units is None:
        eligible = [r for r in rows if r["gain"] >= incumbent["gain"]
                    and r["rms_gain"] >= incumbent["rms_gain"]]
        return choose_single_ceiling([incumbent, *eligible])

    selected = incumbent
    for _, group in groupby(sorted(rows, key=_parameters), key=_parameters):
        eligible = (r for r in group if _passes(r, selected, config, units))
        # Each model at this complexity is compared with the same selected fit.
        # Prefer the best primary gain, then alternate gain, name and parameters.
        selected = min(eligible, default=selected,
                       key=lambda r: (-r["gain"], -r["rms_gain"], r.get("name", ""), parameter_key(r)))
    return selected
