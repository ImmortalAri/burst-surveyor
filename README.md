# burst surveyor

burst surveyor automatically fits dedispersed radio bursts and folded pulsar profiles. It estimates starting parameters from the observed intensity, compares models with different component counts and scattering, and exports the selected reconstruction on the original frequency and time grid using [FitBurst](https://github.com/CHIMEFRB/fitburst).

## How the fit works

For a burst, the search averages usable frequency channels over the full band and over narrower bands, then looks for peaks at several smoothing widths. Those peaks give starting times and widths for a joint fit to the dynamic spectrum. The search tries models with and without a scattering tail and checks the residuals for missed emission.

## Fit an observation

Follow the [installation instructions](docs/guide.md#installation), then run the bundled example in a fresh output directory.

```sh
burstsurveyor example two-pulse.npz
burstsurveyor fit two-pulse.npz run --workers 1
burstsurveyor verify run
```

The expected fit has two components near 24.5 and 36.5 ms, with no scattering selected. `run/results.json` records the component count, scores and path to the reconstruction. To fit your own data, replace `two-pulse.npz` with an observation or a directory of NPZ files. [Example output](examples/README.md#bundled-two-pulse-example) · [Input format](docs/reference.md)

## Review and citation

To generate figures and screen for possible missed components, use `prepare`. AI-assisted review is optional. [Review guide](docs/guide.md#figures-and-residuals) · [AI-assisted review](docs/ai-assisted-review/README.md)

If you publish results obtained with burst surveyor, cite the software and the FitBurst paper by Fonseca et al. (2024). [Software citation](CITATION.cff) · [FitBurst paper](https://doi.org/10.3847/1538-4365/ad27d6)
