# Burst Surveyor

Burst Surveyor fits dedispersed radio bursts on their frequency–time grid. It searches full-band and sub-band profiles, fits overlapping Gaussian or scattered pulses and saves a reconstruction and residual diagnostics. The default search runs on a CPU with NumPy and SciPy. It uses its own pulse integrals and optimizer.

**A fitted component is a model term.** To test whether fewer arrivals suffice, the search lets each pulse change brightness across the band. Weak neighbors can still disappear, and drift or unresolved dispersion can look like extra pulses or scattering.

## Run the simulated example

From this checkout in a fresh 64-bit CPython 3.12–3.15 environment, run

```sh
python -m pip install -c constraints.txt .
burstsurveyor example two-pulse.npz
burstsurveyor fit two-pulse.npz run --workers 1
burstsurveyor verify run
burstsurveyor review run --sample-clean 1
```

The two fitted arrivals should be near 24.5 and 36.5 ms at 600 MHz. Open `run/results.json` for the component count, scores and file paths. Verification checks file integrity. Inspect the residuals before using a fit.

[![Simulated burst, fitted dynamic spectrum and residual](examples/two-pulse-fit.png)](examples/README.md)

- [Use your own observations](docs/guide.md) and check [array formats and units](docs/reference.md).
- Follow the [two-pulse example](examples/README.md) or open `docs/index.html` locally.
- Read the [model and selection equations](docs/methods.md) and [paired validation results](docs/validation.md).

Folded pulsar profiles, experimental spectral searches and the reference exporter require the optional [FitBurst installation](docs/guide.md#installation). The default burst search uses channel centres. It does not correct unresolved intra-channel smearing or provide calibrated parameter intervals.

## Citation

Cite [Burst Surveyor](CITATION.cff) with the revision used. The pulse and spectral conventions follow [Fonseca et al. (2024)](https://doi.org/10.3847/1538-4365/ad27d6). See the [upstream attribution](vendor/NOTICE.md) and [MIT license](LICENSE).
