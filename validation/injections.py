"""Generate independent known-truth dynamic spectra for the bounded search."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr
from scipy.stats import exponnorm

CASES = ("smooth", "ripple", "two_lobes", "scintillation", "low_snr", "scattered",
         "smeared", "masked", "separated", "overlap", "different_bands", "weak", "triple")
DT = .001
FREQ = 400 + (np.arange(64) + .5)*6.25
K = 4149.377593360996
SPAN = np.ptp(FREQ**-2)


def inject(case, seed):
    rng = np.random.default_rng(seed)
    edges = np.arange(145) - .5
    t = rng.uniform(47, 53)
    width = rng.uniform(1.7, 2.6)
    dm = rng.uniform(-.16, .16)
    tau = rng.uniform(5, 9) if case == "scattered" else 0.
    x = (FREQ - 600)/200
    phase = rng.uniform(0, 2*np.pi)
    flat = np.ones_like(x)
    spectrum = np.exp(-.5*((x-.1)/.78)**2)
    if case == "ripple":
        spectrum = 1 + .85*np.cos(10*x+phase)
    elif case == "two_lobes":
        spectrum = np.exp(-.5*((abs(x)-.56)/.15)**2)
    elif case == "scintillation":
        field = gaussian_filter1d(rng.normal(size=(2,len(x))), 1.2, axis=1)
        spectrum = (field**2).sum(axis=0)
    elif case == "different_bands":
        spectrum = np.exp(-.5*((x+.48)/.33)**2)
    components = [(t, width, spectrum, 10 if case == "low_snr" else 65)]
    if case == "different_bands":
        components.append((t+1.65*width, width, np.exp(-.5*((x-.48)/.33)**2), 55))
    elif case == "overlap":
        components.append((t+2.45*width, width, spectrum, 45))
    elif case == "weak":
        components.append((t+3*width, 1.6, flat, 10))
    elif case in ("separated", "triple"):
        components.append((t+22, 2.5, flat, 38))
        if case == "triple":
            components.append((t+45, 1.8, 1+.6*np.sin(6*x+phase), 26))

    signal = np.zeros((len(x),len(edges)-1))
    for arrival, sigma, brightness, snr in components:
        delay = K*dm*(FREQ**-2 - 600.**-2)/DT
        v = (edges[None,:] - arrival - delay[:,None])/sigma
        if tau:
            cdf = exponnorm.cdf(v, (tau/sigma*(FREQ/600)**-4)[:,None])
        elif case == "smeared":
            # Incoherent dedispersion at 35 pc/cm^3 plus the residual DM.
            # Integrate a uniform 6.25 MHz channel by 64 midpoint samples.
            cdf = np.zeros_like(v)
            for df in ((np.arange(64)+.5)/64-.5)*6.25:
                intra = K*(35+dm)*((FREQ+df)**-2-FREQ**-2)/DT
                cdf += ndtr(v-intra[:,None]/sigma)/64
        else:
            cdf = ndtr(v)
        part = brightness[:,None]*np.diff(cdf,axis=1)
        signal += snr*part/np.linalg.norm(part)
    y = signal + rng.normal(size=signal.shape) + rng.normal(0,.3,(len(x),1))
    if case == "masked":
        y[::5] = 0.
        y[22:30] = np.nan
        y[41,9] += 14.
    truth = dict(times=[c[0] for c in components], widths=[c[1] for c in components],
                 dm=dm, tau=tau)
    return y, signal, truth


def generate(folder, split):
    folder.mkdir(parents=True, exist_ok=True)
    grid = dict(res_time=DT, res_freq=6.25, freqs_bin0=400., times_bin0=0., is_dedispersed=True)
    seeds = {"dev": range(3), "audit": range(100,110), "test": range(700,710)}[split]
    with (folder/"cases.csv").open("w",newline="",encoding="utf-8") as f:
        table = csv.DictWriter(f,fieldnames=["id","path","case","seed","truth"])
        table.writeheader()
        for i, case in enumerate(CASES):
            for j in seeds:
                seed = 1000*i + j
                y, signal, truth = inject(case,seed)
                path = folder/f"{case}-{j}.npz"
                np.savez(path, data_full=y.astype("float32"),metadata=json.dumps(grid),truth=signal)
                table.writerow(dict(id=path.stem,path=path.resolve(),case=case,seed=seed,
                                    truth=json.dumps(truth)))


if __name__ == "__main__":
    generate(Path(sys.argv[1]),sys.argv[2])
