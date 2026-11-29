"""Compare bounded FRB candidates on their common native pixels."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .proposals import choose_single_ceiling


def validate_refinement(mode, penalized_refinement):
    if not isinstance(penalized_refinement, bool):
        raise ValueError("penalized_refinement must be a boolean")
    if penalized_refinement and mode != "bounded":
        raise ValueError("Penalized refinement requires bounded mode")


def noise_units(data):
    """Estimate the gain from fitting one noise degree of freedom under each weighting."""
    grouped_variance = np.var(data.y[:, data.noise_time], axis=1, ddof=1)
    # Account for excess variance within a group, then correlation between
    # neighbouring time bins and frequency groups. The AR(1) factors are estimates.
    primary = max(1.0, float(np.median(grouped_variance)))
    for rho in (data.rho, data.rho_freq):
        primary *= (1 + rho) / (1 - rho)
    channels = data.indices
    rms_ratio = float(np.mean(data.var[channels] / data.rms_var[channels]))
    return primary, primary * rms_ratio


def added_overlap(candidate, incumbent, config):
    """Does an added component coincide with another arrival at 600 MHz?"""
    if candidate["n"] <= incumbent["n"]:
        return False
    components = np.asarray(candidate["x"][:5 * candidate["n"]], dtype=float).reshape(-1, 5)
    times = components[:, 1]
    old_times = np.asarray(incumbent["x"][1:5 * incumbent["n"]:5])
    _, matched = linear_sum_assignment(abs(old_times[:, None] - times))
    separation = abs(times[:, None] - times)
    widths = np.exp(components[:, 2])
    threshold = config["refinement_overlap_width"] * np.hypot(widths[:, None], widths)
    if candidate["scatter"]:
        threshold = np.maximum(threshold, config["refinement_overlap_tail"] * np.exp(candidate["x"][-1]))
    np.fill_diagonal(separation, np.inf)
    added = np.ones(len(times), dtype=bool)
    added[matched] = False
    return bool(np.any(separation[added] < threshold[added]))


def select(rows, incumbent, config, units):
    eligible = [incumbent]
    base_k = 5 * incumbent["n"] + int(incumbent["scatter"])
    for row in rows:
        changes = [row[key] - incumbent[key] for key in ("gain", "rms_gain")]
        if min(changes) < 0:
            continue
        delta_k = 5 * row["n"] + int(row["scatter"]) - base_k
        if units is not None and delta_k > 0:
            multiplier = config["refinement_overlap_multiplier"] if added_overlap(row, incumbent, config) else 1
            hurdles = [multiplier * max(config["refinement_penalty"] * unit * delta_k,
                                        config["refinement_fraction"] * max(0.0, incumbent[key]))
                       for key, unit in zip(("gain", "rms_gain"), units)]
            if any(change <= hurdle for change, hurdle in zip(changes, hurdles)):
                continue
        eligible.append(row)

    if units is None:  # Default for bounded fits and folded profiles.
        return choose_single_ceiling(eligible)

    def rank(row):
        k = 5 * row["n"] + int(row["scatter"])
        return (row["gain"] - config["refinement_penalty"] * units[0] * k, -k)

    return max(eligible, key=rank)
