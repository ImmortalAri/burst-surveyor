# Burst Surveyor

Burst Surveyor fits dedispersed radio bursts on their frequency–time grid. It searches full-band and sub-band profiles, fits overlapping Gaussian or scattered pulses and saves the reconstruction and residuals. The default burst search runs on a CPU with NumPy and SciPy.

[![A narrow spike, a weak shoulder and three broader pulses. The four-component trial runs under the shoulder, while the five-component fit follows it.](examples/knife-edge-fit.png)](https://immortalari.github.io/burst-surveyor/#knife-edge)

**Watch the shoulder near 15 ms.** In this simulation the broadest pulse is eight times as wide as the narrowest. The dotted four-component trial misses the bump on the rising edge of the broad pulse. The dashed orange fit catches it, though the optimizer hits its iteration limit. The shaded curves show the five fitted components. [Inspect the fit and residual](https://immortalari.github.io/burst-surveyor/#knife-edge-fit).

**Make just that shoulder 1.6% fainter** and keep the noise identical. Surveyor now selects four components. In the 650–750 MHz band the missed pulse stands out as a bright streak in the residual. This pair illustrates a borderline decision in one noise draw. [Compare the two runs](https://immortalari.github.io/burst-surveyor/#knife-edge-detail).

[![The two observed profiles look nearly identical. Only the four-component fit on the right leaves a bright residual near 700 MHz.](docs/figures/knife-edge-views/detail.png)](https://immortalari.github.io/burst-surveyor/#knife-edge-detail)

## Fit the five simulations

From the repository root in a fresh 64-bit CPython 3.12–3.15 environment, run

```sh
python -m pip install -c constraints.txt .
burstsurveyor fit examples/events gallery-run --workers 1
burstsurveyor verify gallery-run
burstsurveyor review gallery-run --sample-clean 2
```

Open `gallery-run/results.json` for the fitted counts, scores and file paths. [See the injected parameters and reproduce the figures](examples/README.md), or open `docs/index.html` locally.

## Drift and overlap

[![Five simulated pulses drift down the band. Surveyor recovers their overlapping tails and leaves a noise-like residual.](examples/drifting-train-fit.png)](https://immortalari.github.io/burst-surveyor/#drifting-train)

**Five pulses drift from 741 to 452 MHz.** Scattering stretches their tails toward later times, especially at low frequencies. Surveyor recovers a scattering time of 1.48 ms at 600 MHz for an injected 1.45 ms. [Compare the observation, injection, fit and residual](https://immortalari.github.io/burst-surveyor/#drifting-train).

## How many pulses?

**Three peaks in the average profile, five patches in the spectrum.** The first pulse lights up two frequency bands. A faint companion overlaps the middle peak. Allowing the brightness of each pulse to vary across channels recovers all four injected arrivals. [Find the weak pulse near 505 MHz](https://immortalari.github.io/burst-surveyor/#patchy-burst-fit).

[![A four-component fit to a burst with a split spectrum and a hidden shoulder.](examples/patchy-burst-fit.png)](https://immortalari.github.io/burst-surveyor/#patchy-burst)

**Six arrivals, five available components.** The default search blends the first two pulses into one. In this close-up, the residual shows two bright patches with a dark trough between them. The review command flags this event with `residual_peak`. [See the full burst](https://immortalari.github.io/burst-surveyor/#crowded).

[![Close-up of the two weak precursors. A single broad model peak misses the dip between them.](docs/figures/crowded-views/detail.png)](https://immortalari.github.io/burst-surveyor/#crowded-detail)

## Using your own data

A fitted component is a model term. Drift, unresolved dispersion and spectral structure can change how many terms a fit needs. Verification checks file integrity. Inspect the residuals before interpreting a fit.

- [Fit and review observations](docs/guide.md) and check [array formats and units](docs/reference.md).
- Read the [model and selection equations](docs/methods.md) and [paired validation results](docs/validation.md).
- Folded pulsar profiles, experimental spectral searches and the reference exporter require the [optional FitBurst installation](docs/guide.md#installation).

The default search uses channel centres. It does not correct unresolved intra-channel smearing or provide calibrated parameter intervals.

## Citation

Cite [Burst Surveyor](CITATION.cff) with the revision used. The pulse and spectral conventions follow [Fonseca et al. (2024)](https://doi.org/10.3847/1538-4365/ad27d6). See the [upstream attribution](vendor/NOTICE.md) and [MIT license](LICENSE).
