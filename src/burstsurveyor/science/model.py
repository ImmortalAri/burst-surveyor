"""Integrated positive-fluence Gaussian and exponentially modified Gaussian."""

import numpy as np
from scipy.special import erfcx, ndtr

REFERENCE_MHZ = 600.0
DISPERSION_SECONDS_MHZ2 = 4149.377593360996
LOG_FREQUENCY_SCALE = 0.3
SQRT_2PI = np.sqrt(2 * np.pi)
SQRT_2 = np.sqrt(2.0)


def gaussian_edge(v, sigma, derivative=True):
    z = v / sigma
    cdf = ndtr(z)
    if not derivative:
        return (cdf,)
    density = np.exp(-0.5 * z * z) / SQRT_2PI
    return cdf, density / sigma, -z * density


def scattered_edge(v, sigma, tau, derivative=True):
    """CDF and partials with respect to v, log sigma and log tau."""
    z = v / sigma
    r = np.broadcast_to(sigma / tau, z.shape)
    u = r - z
    positive = u >= 0
    density = np.exp(-0.5 * z * z) / SQRT_2PI
    # The scaled complementary error function avoids overflow even for
    # arbitrarily short tails. For u < 0 the original exponent is negative.
    term = np.empty_like(z)
    term[positive] = SQRT_2PI / 2 * density[positive] * erfcx(u[positive] / SQRT_2)
    term[~positive] = np.exp(
        r[~positive] * (0.5 * r[~positive] - z[~positive])
    ) * ndtr(-u[~positive])
    cdf = ndtr(z) - term
    if not derivative:
        return (cdf,)
    dv = term / tau
    ds = r * (density - r * term)
    dtau = -ds - z * r * term
    # When tau/sigma is tiny, the two O(1) terms in dtau cancel.
    # Expand -E[s*phi(z-s/r)]/r for s ~ Exp(1) to O(r^-2). The O(r^-3)
    # truncation is smaller than O(r*eps) roundoff beyond eps^(-1/4).
    short = r > 8192
    if np.any(short):
        h = 1 / r[short]
        dtau[short] = -density[short] * h * (1 + 2 * z[short] * h)
        ds[short] = -v[short] * dv[short] - dtau[short]
    return cdf, dv, ds, dtau


class Coordinates:
    def __init__(self, frequency, dt, full_frequency):
        self.frequency = frequency
        self.dt = dt
        self.z = np.log(frequency / REFERENCE_MHZ) / LOG_FREQUENCY_SCALE
        self.inverse_square_span = float(np.ptp(full_frequency ** (-2)))
        if not np.isfinite(self.inverse_square_span) or self.inverse_square_span <= 0:
            raise ValueError("Degenerate dispersion grid")
        self.dispersion = (
            frequency ** (-2) - REFERENCE_MHZ ** (-2)
        ) / self.inverse_square_span
        self.tau_ratio = (frequency / REFERENCE_MHZ) ** (-4)

    def parameters(self, x, n, scatter):
        c = x[: 5 * n].reshape(n, 5)
        return {
            "fluence_intensity_seconds": (np.exp(c[:, 0]) * self.dt).tolist(),
            "arrival_seconds_relative": (c[:, 1] * self.dt).tolist(),
            "gaussian_sigma_seconds": (np.exp(c[:, 2]) * self.dt).tolist(),
            "spectral_index": (c[:, 3] / LOG_FREQUENCY_SCALE).tolist(),
            "spectral_running": (c[:, 4] / LOG_FREQUENCY_SCALE**2).tolist(),
            "residual_dm_pc_cm3": x[5 * n]
            * self.dt
            / (DISPERSION_SECONDS_MHZ2 * self.inverse_square_span),
            "tau_seconds": np.exp(x[-1]) * self.dt if scatter else 0.0,
            "reference_mhz": REFERENCE_MHZ,
            "scattering_index": -4.0,
            "dispersion_index": -2.0,
        }


def _linear_pulse(x, n, scatter, coords, channels, t, derivative=False, group_offsets=None):
    """Predict on centres t in bin units. Truncate only at negligible tail mass."""
    n_freq, n_time = (len(coords.z[channels]), len(t))
    result = np.zeros((n_freq, n_time))
    jac = np.zeros((len(x), n_freq, n_time)) if derivative else None
    z = coords.z[channels]
    disp = coords.dispersion[channels]
    delay = x[5 * n] * disp
    if group_offsets is not None:
        delay = delay - group_offsets
    elif hasattr(coords, "channel_time_offset_bins"):
        delay = delay - coords.channel_time_offset_bins[channels]
    tau = (np.exp(x[-1]) * coords.tau_ratio[channels])[:, None] if scatter else None
    edge = scattered_edge if scatter else gaussian_edge
    shared_edges = len(t) and np.all(np.diff(t) == 1)
    if shared_edges:
        edges = np.empty(n_time + 1)
        edges[:-1] = t - 0.5
        edges[-1] = t[-1] + 0.5
    for i, (log_fluence, arrival, log_sigma, slope, curvature) in enumerate(
        x[: 5 * n].reshape(n, 5)
    ):
        sigma = np.exp(log_sigma)
        centres = arrival + delay
        a, b = np.searchsorted(
            t,
            [
                centres.min() - 10 * sigma - 0.5,
                centres.max() + 10 * sigma + 0.5 + (30 * tau.max() if scatter else 0.0),
            ],
        )
        if a == b:
            continue
        params = (sigma, tau, derivative) if scatter else (sigma, derivative)
        if shared_edges:
            values = edge(edges[None, a:b+1] - centres[:, None], *params)
            hi = tuple(x[:, 1:] for x in values)
            lo = tuple(x[:, :-1] for x in values)
        else:
            # Held-time validation can leave gaps between samples.
            v = t[None, a:b] - centres[:, None]
            hi = edge(v + 0.5, *params)
            lo = edge(v - 0.5, *params)
        fluence = np.exp(log_fluence + slope * z + curvature * z * z)[:, None]
        piece = fluence * (hi[0] - lo[0])
        result[:, a:b] += piece
        if derivative:
            arrival_d = fluence * (lo[1] - hi[1])
            jac[5 * i : 5 * i + 5, :, a:b] = (
                piece,
                arrival_d,
                fluence * (hi[2] - lo[2]),
                piece * z[:, None],
                piece * z[:, None] ** 2,
            )
            jac[5 * n, :, a:b] += arrival_d * disp[:, None]
            if scatter:
                jac[-1, :, a:b] += fluence * (hi[3] - lo[3])
    return (result, jac)


def periodic_images(x, n, scatter, coords, channels, t):
    """Period translations covering Gaussian10-sigma and exponential30-tau tails."""
    period = getattr(coords, 'period_bins', None)
    if period is None:
        return range(0, 1)
    parts = np.asarray(x[:5*n]).reshape(n, 5)
    sigma = np.exp(parts[:, 2]).max()
    delay = x[5*n] * coords.dispersion[channels]
    tau = np.exp(x[-1]) * coords.tau_ratio[channels].max() if scatter else 0.
    left = parts[:, 1].min() + delay.min() - 10*sigma
    right = parts[:, 1].max() + delay.max() + 10*sigma + 30*tau
    first = int(np.floor((left-t[-1]-.5)/period))
    last = int(np.ceil((right-t[0]+.5)/period))
    return range(first, last+1)


def pulse(x, n, scatter, coords, channels, t, derivative=False):
    period = getattr(coords, 'period_bins', None)
    if period is None:
        return _linear_pulse(x,n,scatter,coords,channels,t,derivative)
    result = np.zeros((len(channels),len(t)))
    jac = np.zeros((len(x),len(channels),len(t))) if derivative else None
    for image in periodic_images(x,n,scatter,coords,channels,t):
        value,gradient = _linear_pulse(x,n,scatter,coords,channels,t+image*period,derivative)
        result += value
        if derivative: jac += gradient
    return result,jac
