"""Recreate the gallery observations without using burst surveyor's pulse model."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import exponnorm


# Each row is one arrival: centre at 600 MHz and Gaussian sigma in ms,
# then (unscattered height, peak MHz, bandwidth MHz) for each spectral lobe.
TRAIN = (
    (8.0, 1.05, [(9, 741, 48)]),
    (14.0, .76, [(14, 674, 65)]),
    (19.5, 1.02, [(14, 585, 50)]),
    (25.5, .85, [(15, 527, 47)]),
    (32.0, .93, [(23, 452, 48)]),
)
PATCHY = (
    (10.5, 1.12, [(7, 490, 32), (9, 708, 37)]),
    (21.5, 1.55, [(9, 607, 46)]),
    (24.5, .95, [(3, 505, 38)]),
    (34.0, 1.38, [(7, 518, 51)]),
)
# Same six pulses, noise and grid as the original crowded example.
CROWDED = (
    (21.5, 1.00, [(1.7, 565, 80)]),
    (25.5, .95, [(1.8, 550, 77)]),
    (30.0, .80, [(1.9, 515, 79)]),
    (35.5, 1.35, [(17, 535, 79)]),
    (44.5, 1.25, [(15, 475, 89)]),
    (59.5, 1.125, [(11, 455, 70)]),
)


def knife_edge(height):
    """Change just the narrow shoulder, keeping the same noise and baselines."""
    pulses = (
        (8.75, .32, [(18, 713, 64)]),
        (15.5, .62, [(height, 704, 40)]),
        (19.5, 2.62, [(4.6, 600, 93)]),
        (29.5, .66, [(13, 479, 46)]),
        (39., 1.43, [(6, 675, 73)]),
    )
    return dict(pulses=pulses, dm=.28, tau=1.15, seed=427)


CASES = {
    "knife-edge": knife_edge(6.1),
    "knife-edge-faint": knife_edge(6.0),
    "drifting-train": dict(pulses=TRAIN, dm=.23, tau=1.45, seed=503),
    "patchy-burst": dict(pulses=PATCHY, dm=-.26, tau=0., seed=809),
    "crowded": dict(pulses=CROWDED, dm=0., tau=0., seed=1170, channels=96,
                    samples=168, dt=.5, noise=.42, baseline=0.),
}


def simulate(pulses, dm, tau, seed, channels=128, samples=192, dt=.25, noise=1., baseline=.3):
    """Return the noisy data, input metadata and noiseless signal (for display only)."""
    df = 400 / channels
    grid = dict(res_time=dt / 1000, res_freq=df, freqs_bin0=400., times_bin0=0.,
                is_dedispersed=True)
    freq = 400 + (np.arange(channels) + .5) * df
    # Residual cold-plasma delay in ms for MHz and pc cm^-3, relative to 600 MHz.
    delay = 4.149377593360996e6 * dm * (freq**-2 - 600.**-2)
    edges = (np.arange(samples + 1) - .5) * dt - delay[:, None]
    signal = np.zeros((channels, samples))
    for center, width, lobes in pulses:
        spectrum = sum(height * np.exp(-.5 * (np.log(freq / peak) / (band / peak))**2)
                       for height, peak, band in lobes)
        # Integrate the Gaussian or its exponential convolution over each sample.
        z = (edges - center) / width
        if tau:
            cdf = exponnorm.cdf(z, (tau / width * (freq / 600)**-4)[:, None])
        else:
            cdf = ndtr(z)
        signal += spectrum[:, None] * np.diff(cdf, axis=1) * width * np.sqrt(2 * np.pi) / dt

    rng = np.random.default_rng(seed)
    data = rng.normal(0., noise, signal.shape) + rng.normal(0., baseline, (channels, 1))
    return (data + signal).astype("float32"), grid, signal


def generate(destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name, case in CASES.items():
        raw, grid, _ = simulate(**case)
        with (destination / f"{name}.npz").open("xb") as stream:
            np.savez_compressed(stream, data_full=raw, metadata=json.dumps(grid))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="fresh directory for the gallery NPZ files")
    generate(parser.parse_args().destination)
