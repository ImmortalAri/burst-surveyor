"""Check temporal residuals after projecting out one scale per channel."""

import numpy as np

DISCOVERY_FLOOR = 6.0
CHECK_FLOOR = 3.0


def _residual_tile(data, ids, model):
    centered = data.e.raw[ids].astype(float) - data.base[ids, None]
    if model is not None:
        pred = model[ids].astype(float)
        pred -= pred.mean(axis=1, keepdims=True)
        energy = np.sum(pred * pred, axis=1)
        scale = np.divide(
            np.sum(centered * pred, axis=1),
            energy,
            out=np.zeros(len(ids)),
            where=energy > 0,
        )
        # Test temporal shape after removing brightness errors in each channel.
        centered -= scale[:, None] * pred
    return centered


def _profile(data, ids, model):
    profile = np.zeros(data.e.length)
    for ii in data.e.tiles(ids):
        profile += (
            _residual_tile(data, ii, model) / np.sqrt(data.var[ii, None])
        ).sum(axis=0)
    return profile / np.sqrt(len(ids))


def _window_scores(profile, width, periodic=False):
    if periodic:
        profile = np.r_[profile, profile[:width-1]]
    summed = np.r_[0.0, np.cumsum(profile)]
    values = (summed[width:] - summed[:-width]) / np.sqrt(width)
    center = np.median(values)
    spread = max(1.0, 1.4826 * np.median(np.abs(values - center)))
    return (values - center) / spread


def discover(data, train, signal, *, sign=1):
    """Find the strongest signed residual in the discovery channels."""
    nf, nt = data.e.raw.shape
    bands = []
    for splits in (1, 2, 4):
        edges = np.linspace(0, nf, splits + 1, dtype=int)
        bands.extend(zip(edges[:-1], edges[1:]))
    counts = [int(np.sum((train >= lo) & (train < hi))) for lo, hi in bands]
    profiles = [np.zeros(nt) for _ in bands]
    for ii in data.e.tiles(train):
        residual = _residual_tile(data, ii, signal) / np.sqrt(data.var[ii, None])
        for (lo, hi), profile in zip(bands, profiles):
            profile += residual[(ii >= lo) & (ii < hi)].sum(axis=0)
    # A physical pulse may span thousands of bins on a finely sampled input.
    widths = [2**power for power in range(max(1, nt // 3).bit_length())]
    best = None
    for (lo, hi), count, profile in zip(bands, counts, profiles):
        if count < 3:
            continue
        profile /= np.sqrt(count)
        if sign < 0:
            profile *= -1
        for width in widths:
            z = _window_scores(profile, width, bool(getattr(data, "c", {}).get("periodic")))
            start = int(np.argmax(z))
            if best is None or z[start] > best[0]:
                best = float(z[start]), (int(lo), int(hi)), (start, start + width)
    if best is None or best[0] < DISCOVERY_FLOOR:
        return None
    return dict(
        discovery_score=best[0],
        channel_bins=list(best[1]),
        time_bins=list(best[2]),
    )


def evidence(data, ids, model, packet):
    """Score the same band and time interval in a different channel set."""
    lo, hi = packet["channel_bins"]
    first, last = packet["time_bins"]
    ii = ids[(ids >= lo) & (ids < hi)]
    if len(ii) < 3:
        return None
    periodic = bool(getattr(data, "c", {}).get("periodic"))
    scores = _window_scores(_profile(data, ii, model), last - first, periodic)
    return float(scores[first % data.e.length])
