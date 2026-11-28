# burst surveyor

burst surveyor automatically fits dedispersed radio bursts and folded pulsar profiles. It estimates starting parameters from the observed intensity, compares models with different component counts and with or without scattering, and exports the selected model on the original frequency and time grid. The default burst fit uses Surveyor’s bin-integrated pulse model throughout. [FitBurst](https://github.com/CHIMEFRB/fitburst) is available for reference exports and is required for folded pulsar and experimental spectral modes.

## Fit an observation

In a fresh Python 3.12 or 3.13 environment, install the [v0.3.1 GitHub release](https://github.com/ImmortalAri/burst-surveyor/releases/tag/v0.3.1) with its tested dependency versions.

```sh
python -m pip install -c https://github.com/ImmortalAri/burst-surveyor/releases/download/v0.3.1/constraints.txt https://github.com/ImmortalAri/burst-surveyor/releases/download/v0.3.1/burst_surveyor-0.3.1-py3-none-any.whl
```

For releases on PyPI, use `python -m pip install burst-surveyor`. To check the installation, generate and fit the bundled two-pulse example.

```sh
burstsurveyor example two-pulse.npz
burstsurveyor fit two-pulse.npz run --workers 1
burstsurveyor verify run
```

[Installation from source and optional FitBurst support](https://github.com/ImmortalAri/burst-surveyor/blob/v0.3.1/docs/guide.md#installation)

The fit recovers two components near 24.5 and 36.5 ms and selects zero scattering. `run/results.json` records the component count, scores and path to the reconstruction. To fit your own data, replace `two-pulse.npz` with an [observation in NPZ format](https://github.com/ImmortalAri/burst-surveyor/blob/v0.3.1/docs/reference.md) or a directory of observations. Use a new output directory for each run. The default burst fit uses [measured channel time offsets](https://github.com/ImmortalAri/burst-surveyor/blob/v0.3.1/docs/reference.md#channel-timing) when the input supplies them.

## How the fit works

For a burst, the search averages usable frequency channels over the full band, halves and quarters. It looks for peaks at several smoothing widths. Their positions and widths supply starting estimates for Gaussian components, which are fitted jointly to the dynamic spectrum. The search tests models with and without a scattering tail and checks the residuals for missed emission. It scores each candidate by the reduction in noise-weighted squared error on the original grid and favors simpler fits when scores are close.

The [methods walkthrough](https://github.com/ImmortalAri/burst-surveyor/blob/v0.3.1/docs/methods.md) follows the bundled observation from its first peak guesses through the scoring and stopping rules to the saved model and residuals.

## Reviewing fits

Use [`prepare`](https://github.com/ImmortalAri/burst-surveyor/blob/v0.3.1/docs/guide.md#figures-and-residuals) to generate figures and screen for possible missed components. You can inspect the results yourself or use the [optional AI-assisted review instructions](https://github.com/ImmortalAri/burst-surveyor/blob/v0.3.1/docs/ai-assisted-review/README.md).

For a completed bounded fit, [`route-rescue`](https://github.com/ImmortalAri/burst-surveyor/blob/v0.3.1/docs/selection.md#opt-in-rescue-routing) can try one targeted refit when the observed residual supports it. The synthetic example shows how it separates two blended peaks.

## Citation

If you publish results obtained with burst surveyor, cite [the software](https://github.com/ImmortalAri/burst-surveyor/blob/v0.3.1/CITATION.cff) and [Fonseca et al. (2024)](https://doi.org/10.3847/1538-4365/ad27d6).
