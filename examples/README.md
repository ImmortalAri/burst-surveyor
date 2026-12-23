# Two pulses in a simulated burst

[Open the five-stage walkthrough](../docs/index.html) in a browser from a local checkout. The plots share time, frequency and intensity scales.

The [generator](../src/burstsurveyor/example.py) adds two Gaussian pulses to Gaussian noise and a frequency-dependent baseline. The sample duration is 0.5 ms. The input has no residual dispersion or scattering.

| Pulse | Injected arrival | Fitted arrival at 600 MHz | Injected Gaussian σ | Spectral peak |
| --- | ---: | ---: | ---: | ---: |
| First | 24.50 ms | 24.49 ms | 1.35 ms | 640 MHz |
| Second | 36.50 ms | 36.58 ms | 1.70 ms | 490 MHz |

The best recorded one-component trial leaves a positive residual near 36.5 ms and 490 MHz. The selected two-component fit recovers the weaker pulse. This fixed example checks installation and illustrates the search. It gives no population recovery rate.

![Observed spectrum, two-component reconstruction and residual, with the weighted profile above.](two-pulse-fit.png)

## Reproduce the result

From the repository root after [installation](../README.md), choose a fresh output directory.

```sh
burstsurveyor fit examples/two-pulse.npz example-run --workers 1
burstsurveyor verify example-run
python examples/render_synthetic_examples.py example-run
```

The renderer checks the input checksum, fit status, component count, scattering choice and both gains against [expected.json](expected.json). It replaces the overview above and the five walkthrough figures. Each trial has its own fitted constant per channel. The walkthrough shows both trials relative to the final baseline so the residuals include that difference.
