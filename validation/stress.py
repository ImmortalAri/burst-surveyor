"""Additional count tests on variable grids. Compare paired runs with summarize.py."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import exponnorm

if __package__:
    from .injections import DT, K
else:
    from injections import DT, K


PAIRS = {f"{band}_{gap}_{snr}": (band, gap, snr)
         for band in ("shared", "distinct") for gap in (1.75, 2.5) for snr in (8, 18)}
CASES = ("patchy_pair", "scattered_lobes", "lobes_64", "lobes_1024",
         "white", "ar1", "common", "low_snr", *PAIRS)


def inject(case, seed):
    """Signal strengths are L2 norms in white unit noise, before adding correlations."""
    channels = {"white": 512, "ar1": 512, "common": 512,
                "lobes_1024": 1024, "large": 4096}.get(case, 64)
    bins = 2048 if case == "large" else 144
    f = 400 + (np.arange(channels)+.5)*400/channels
    x = (f-600)/200
    smooth = np.exp(-.5*((x-.1)/.78)**2)
    lobes = np.exp(-.5*((np.abs(x)-.56)/.15)**2)
    t = 1000. if case == "large" else 45.
    sigma = 2.
    dm = .05
    tau = 6. if case == "scattered_lobes" else 0.
    if case == "patchy_pair":
        components = [(t, lobes, 65), (t+23, smooth, 18)]
    elif case in PAIRS:
        band, gap, strength = PAIRS[case]
        first = second = smooth
        if band == "distinct":
            first = np.exp(-.5*((x+.48)/.33)**2)
            second = first[::-1]
        components = [(t, first, 65), (t+gap*sigma, second, strength)]
    elif case in ("lobes_64", "lobes_1024", "scattered_lobes", "large"):
        components = [(t, lobes, 80 if case == "large" else 65 if tau else 35)]
    else:
        components = [(t, smooth, 10 if case == "low_snr" else 65)]

    delay = K*dm*(f**-2-600.**-2)/DT
    edges = np.arange(bins+1) - .5 - delay[:, None]
    signal = np.zeros((channels, bins))
    for arrival, spectrum, strength in components:
        v = (edges-arrival)/sigma
        cdf = exponnorm.cdf(v, (tau/sigma*(f/600)**-4)[:, None]) if tau else ndtr(v)
        pulse = spectrum[:, None]*np.diff(cdf, axis=1)
        signal += strength*pulse/np.linalg.norm(pulse)

    rng = np.random.default_rng(seed)
    noise = rng.normal(size=signal.shape)
    if case == "ar1":
        # Stationary frequency correlation with unit marginal variance.
        for j in range(1, channels):
            noise[j] = .5*noise[j-1] + np.sqrt(.75)*noise[j]
    elif case == "common":
        noise += .35*rng.normal(size=bins)
    grid = dict(res_time=DT, res_freq=400/channels, freqs_bin0=400.,
                times_bin0=0., is_dedispersed=True)
    truth = dict(times=[c[0] for c in components], widths=[sigma]*len(components),
                 dm=dm, tau=tau, channels=channels)
    return dict(data_full=(signal+noise).astype("float32"), metadata=json.dumps(grid),
                truth=signal), truth


def generate(folder, split):
    cases = ("large",) if split == "large" else CASES
    start, draws = {"dev": (710000, 3), "test": (720000, 8), "large": (730000, 1)}[split]
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"cases.csv").open("x", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        table.writerow(["id", "path", "case", "seed", "truth"])
        for i, case in enumerate(cases):
            for j in range(draws):
                seed = start + 100*i + j
                arrays, truth = inject(case, seed)
                path = folder/f"{case}-{seed}.npz"
                np.savez(path, **arrays)
                table.writerow([path.stem, path.resolve(), case, seed, json.dumps(truth)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("split", choices=("dev", "test", "large"))
    args = parser.parse_args()
    generate(args.folder, args.split)
