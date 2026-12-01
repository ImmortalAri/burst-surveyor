# burst surveyor

burst surveyor automatically fits dedispersed radio bursts and folded pulsar profiles. It estimates starting parameters from the observed intensity, compares models with different component counts and with or without scattering, and exports the selected model on the original frequency and time grid. The default burst fit uses a bin-integrated pulse model. [FitBurst](https://github.com/CHIMEFRB/fitburst) is available for reference exports and is required for folded pulsar and experimental spectral modes.

## Fit an observation

Install burst surveyor from PyPI in a fresh environment with standard 64-bit CPython 3.12 through 3.15.

```sh
python -m pip install burst-surveyor
```

Run the bundled two-pulse example to write the observation to disk, fit it, and verify the output.

```sh
burstsurveyor example two-pulse.npz
burstsurveyor fit two-pulse.npz run
burstsurveyor verify run
```

See the [installation guide](docs/guide.md#installation) for source installs, release wheels and optional FitBurst support.

The fit recovers two components near 24.5 and 36.5 ms and selects zero scattering. `run/results.json` records the component count, scores and path to the reconstruction. To fit your own data, replace `two-pulse.npz` with an [observation in NPZ format](docs/reference.md) or a directory of observations. Use a new output directory for each run. The default burst fit uses [measured channel time offsets](docs/reference.md#channel-timing) when the input supplies them.

[![Selected fit of the simulated two-pulse observation, with the observed profile, fitted spectrum and residuals.](examples/two-pulse-fit.png)](https://immortalari.github.io/burst-surveyor/two-pulse.html)

## How the fit works

For a burst, the search averages usable frequency channels over the full band, halves and quarters. It looks for peaks at several smoothing widths. Their positions and widths supply starting estimates for Gaussian components, which are fitted jointly to the dynamic spectrum. The search tests models with and without a scattering tail and checks the residuals for missed emission. It scores each candidate by the reduction in noise-weighted squared error on the original grid and favors simpler fits when scores are close.

The [methods walkthrough](docs/methods.md) follows the bundled synthetic observation from its first peak guesses through the scoring and stopping rules. In the [interactive example](https://immortalari.github.io/burst-surveyor/two-pulse.html), switch between the observation, the one-component trial, the selected two-component fit and their residuals.

The [fit gallery](examples/README.md) includes the bundled examples. The [validation results](docs/validation.md) use public CHIME/FRB Catalog 2 intensity data, and the [selection guide](docs/selection.md) explains the search in each fitting mode.

## Reviewing fits

Use [`prepare`](docs/guide.md#figures-and-residuals) to generate figures and screen for possible missed components. You can inspect the results yourself or use the [optional AI-assisted review instructions](docs/ai-assisted-review/README.md).

For a completed bounded fit, [`route-rescue`](docs/selection.md#opt-in-rescue-routing) can try one targeted refit when the observed residual supports it. In the [simulated rescue example](examples/README.md#bundled-rescue-example), the default fit blends two peaks and the refit resolves them.

[![In the simulated rescue example, the default fit blends two peaks and the targeted refit separates them.](examples/route-rescue-crowded-fit.png)](examples/README.md#bundled-rescue-example)

## Citation

If you publish results obtained with burst surveyor, cite [the software](CITATION.cff) and [Fonseca et al. (2024)](https://doi.org/10.3847/1538-4365/ad27d6).
