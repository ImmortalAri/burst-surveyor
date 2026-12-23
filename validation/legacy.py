"""Reproduce the 100 historical count injections, or score their measure.py logs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import exponnorm

from summarize import index, match_pulses


GROUPS = {"smooth": 20, "patchy": 20, "separated": 20, "close": 28, "triple": 12}
GRID = dict(res_time=.001, res_freq=400/48, freqs_bin0=400., times_bin0=0., is_dedispersed=True)


def inject(group, i, seed):
    # Preserve the draw order, dispersion constant and peak normalization of the original test.
    rng = np.random.default_rng(seed)
    phase = rng.uniform(-.4, .4, 48) if i % 2 else np.zeros(48)
    f = 400 + (np.arange(48) + .5)*400/48
    t = np.arange(144) + phase[:, None]
    y = rng.normal(0, rng.uniform(.75, 1.12, 48)[:, None], size=(48, 144))
    y += rng.normal(0, .12, (1, 144)) + rng.normal(.02, .04, (48, 1))
    mu = rng.uniform(39, 44)
    times = [mu]
    if group in ("separated", "triple"):
        times.append(mu + rng.uniform(18, 29))
    if group == "close":
        times.append(mu + rng.uniform(3.2, 6.1))
    if group == "triple":
        times.append(mu + rng.uniform(46, 61))
    tau = (rng.uniform(.55, 2.8)*(600/f)**4)[:, None] if i % 3 == 0 else None
    widths = []
    for j, arrival in enumerate(times):
        sigma = rng.uniform(1.35, 2.65)
        widths.append(sigma)
        if j == 0:
            peak = rng.uniform(2., 4.)
        else:
            peak = rng.uniform(.65, 1.65) if group == "close" else rng.uniform(1.5, 3.2)
        spectrum = np.exp(-.5*((f-rng.uniform(520, 710))/rng.uniform(80, 155))**2)
        if group == "patchy" or (len(times) > 1 and i % 2):
            spectrum *= .16 + .84*np.cos((f-rng.uniform(410, 455))/rng.uniform(24, 46))**2
        if j == 0:
            delay = 4148.808*rng.uniform(-.015, .015)*(f**-2 - 600.**-2)*1000
        z = t - arrival - delay[:, None]
        if tau is None:
            h = ndtr((z+.5)/sigma) - ndtr((z-.5)/sigma)
        else:
            h = (exponnorm.cdf(z+.5, tau/sigma, scale=sigma)
                 - exponnorm.cdf(z-.5, tau/sigma, scale=sigma))
        y += peak*spectrum[:, None]*h/h.max(axis=1, keepdims=True)
    arrays = dict(data_full=y.astype("float32"), metadata=json.dumps(GRID))
    if i % 2:
        arrays["channel_time_offset_s"] = phase*.001
    return arrays, dict(times=times, widths=widths)


def generate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"cases.csv").open("x", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        table.writerow(["id", "path", "case", "seed", "truth"])
        for k, (group, count) in enumerate(GROUPS.items()):
            for i in range(count):
                seed = 82019927 + 100*k + i
                arrays, truth = inject(group, i, seed)
                path = folder/f"sim-{group}-{seed}.npz"
                np.savez_compressed(path, **arrays)
                table.writerow([path.stem, path.resolve(), group, seed, json.dumps(truth)])


def score(folder, log):
    with (folder/"cases.csv").open(newline="", encoding="utf-8") as f:
        cases = index(csv.DictReader(f))
    with log.open(encoding="utf-8") as f:
        run = index(map(json.loads, f))
    if not cases or run.keys() != cases.keys():
        raise ValueError("Measurement IDs differ from the injection roster")
    counts = {}
    for key, case in cases.items():
        row = run[key]
        times = json.loads(case["truth"])["times"]
        accepted = row.get("status") == "provisional"
        exact = accepted and row["n"] == len(times)
        localized = False
        if exact:
            fitted = np.asarray(row["x"])[1:5*row["n"]:5]
            localized = len(list(match_pulses(times, fitted))) == len(times)
        for group in (case["case"], "all"):
            counts.setdefault(group, Counter()).update(events=1, exact=int(exact),
                                                       exact_localized=int(localized),
                                                       over=int(accepted and row["n"] > len(times)),
                                                       under=int(accepted and row["n"] < len(times)),
                                                       unresolved=int(not accepted))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--score", type=Path, nargs="+", help="score existing logs in argument order")
    args = parser.parse_args()
    if args.score:
        for log in args.score:
            print(json.dumps(score(args.folder, log)))
    else:
        generate(args.folder)
