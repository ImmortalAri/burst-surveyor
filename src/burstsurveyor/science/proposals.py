"""Candidate ordering and moment-preserving merge seeds."""

import numpy as np


def parameter_key(row):
    return (
        int(row["n"]),
        bool(row["scatter"]),
        np.asarray(row["x"], dtype=np.float64).tobytes(),
    )


def merge_closest(row, period=None):
    """Warm start one fewer pulse by matching the pair's fluence and time moments."""
    n = row["n"]
    if n < 2:
        raise ValueError("Cannot merge a single component")
    x = np.asarray(row["x"], dtype=float)
    parts = x[:5*n].reshape(n, 5).copy()
    i, j = np.triu_indices(n, 1)
    offsets = parts[j, 1] - parts[i, 1]
    if period is not None:
        offsets = (offsets + period/2) % period - period/2
    widths = np.exp(parts[:, 2])
    best = np.argmin(abs(offsets) / np.maximum(.065, np.hypot(widths[i], widths[j])))
    i, j = i[best], j[best]
    parts[j, 1] = parts[i, 1] + offsets[best]
    pair = parts[[i, j]]
    log_fluence = np.logaddexp(*pair[:, 0])
    weights = np.exp(pair[:, 0] - log_fluence)
    merged = weights @ pair
    variance = weights @ (np.exp(2*pair[:, 2]) + (pair[:, 1] - merged[1])**2)
    merged[0], merged[2] = log_fluence, .5*np.log(variance)
    parts[i] = merged
    return dict(n=n-1, scatter=row["scatter"], name="merge_seed",
                x=np.r_[np.delete(parts, j, axis=0).ravel(), x[5*n:]].tolist())


def simplicity_tolerance(gain, fraction=0.001, floor=0.02):
    return max(floor, fraction * max(0.0, gain))


def choose_single_ceiling(rows, fraction=0.001, floor=0.02):
    """Prefer the simplest candidate within the stated native-gain tolerance."""
    finite = [r for r in rows if np.isfinite(r["gain"])]
    if not finite:
        raise ValueError("No finite candidate")
    best = max(finite, key=lambda r: r["gain"])
    allowance = simplicity_tolerance(best["gain"], fraction, floor)
    return min(
        (r for r in finite if r["gain"] >= best["gain"] - allowance),
        key=lambda r: (5 * r["n"] + int(r["scatter"]), -r["gain"], r.get("name", "")),
    )


def unscattered_seed(row):
    """Match the mean and variance of a scattered pulse at 600 MHz."""
    x = np.asarray(row["x"], dtype=float).copy()
    n = row["n"]
    if row["scatter"]:
        tau = np.exp(x[-1])
        x = x[:-1]
        x[1:5*n:5] += tau
        x[2:5*n:5] = np.log(np.hypot(np.exp(x[2:5*n:5]), tau))
    return dict(n=n, scatter=False, x=x.tolist(), name="null_seed")
