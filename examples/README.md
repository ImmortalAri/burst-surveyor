# Synthetic burst gallery

[Open the interactive gallery](https://immortalari.github.io/burst-surveyor/) or open `docs/index.html` in a browser from the checkout. Select an event and switch between the noisy observation, the noiseless injection, the fit and the residual. Arrow keys move within each row of tabs.

These are selected illustrations. For recovery rates and failure modes across noise draws, see the [validation study](../docs/validation.md). All times in the tables are Gaussian centres at 600 MHz, before scattering. Maxima in a frequency average can occur later.

## Five drifting subbursts

[Observation](events/drifting-train.npz) · [Compare the fit and injection](https://immortalari.github.io/burst-surveyor/#drifting-train-fit)

The spectral peaks move down the band. Residual dispersion curves each pulse, while an exponential tail grows longer toward low frequencies as ν⁻⁴. At 600 MHz the injected scattering time is 1.45 ms and the fitted value is 1.48 ms. The residual dispersion measure changes from +0.230 injected to +0.224 fitted, in pc cm⁻³.

| Spectral peak (MHz) | Injected (ms) | Fitted (ms) |
| ---: | ---: | ---: |
| 741 | 8.00 | 7.98 |
| 674 | 14.00 | 13.99 |
| 585 | 19.50 | 19.49 |
| 527 | 25.50 | 25.47 |
| 452 | 32.00 | 32.03 |

![The observed and recovered drifting train and its residual.](drifting-train-fit.png)

## Four arrivals in three profile peaks

[Observation](events/patchy-burst.npz) · [Inspect the injected signal](https://immortalari.github.io/burst-surveyor/#patchy-burst-truth)

The first arrival has two frequency lobes. A model with smooth spectra used two terms within 0.01 ms of one another to describe them. Allowing the brightness to vary by channel gives one term for that arrival and preserves a weak pulse only 3 ms after the bright middle component. The residual dispersion measure is −0.260 pc cm⁻³ in the simulation and −0.257 pc cm⁻³ in the fit. Both have zero scattering.

| Spectral peak or peaks (MHz) | Injected (ms) | Fitted (ms) |
| ---: | ---: | ---: |
| 490 and 708 | 10.50 | 10.52 |
| 607 | 21.50 | 21.51 |
| 505 | 24.50 | 24.47 |
| 518 | 34.00 | 34.02 |

![Two separated patches belong to the same early arrival, while the second and third pulses overlap.](patchy-burst-fit.png)

## Six arrivals at the five-component limit

[Observation](events/crowded.npz) · [Zoom in on the blended peaks](https://immortalari.github.io/burst-surveyor/#crowded-detail)

This is the original crowded simulation. The first two arrivals share much of the same band. The bounded search fits one broad term between them, leaving a positive residual on either side of a negative one. The weighted residual profile triggers `residual_peak`. The model captures the three strongest pulses closely even though the count is wrong.

| Injected (ms) | Fitted (ms) |
| ---: | ---: |
| 21.50 and 25.50 | 23.66 |
| 30.00 | 30.09 |
| 35.50 | 35.50 |
| 44.50 | 44.50 |
| 59.50 | 59.51 |

![Six simulated pulses, a five-component fit and residual structure around the weak precursors.](crowded-fit.png)

## Reproduce the gallery

After [installation](../README.md), run these commands from the repository root with a fresh output directory. The last command regenerates the tracked figures from the verified predictions.

```sh
burstsurveyor fit examples/events gallery-run --workers 1
burstsurveyor verify gallery-run
burstsurveyor review gallery-run --sample-clean 2
python examples/render_synthetic_examples.py gallery-run
```

[The generator](make_bursts.py) integrates Gaussian or exponentially modified Gaussian profiles over each sample using SciPy. It adds seeded Gaussian noise. The drifting and patchy cases also include a random constant in each channel. The three inputs contain only the noisy intensity array and grid metadata. To regenerate them separately, run `python examples/make_bursts.py fresh-inputs`.

The upper trace is the inverse-variance weighted channel mean. The observation uses the fitted baseline per channel. The residual is the observation minus the saved signal. Each event shares a viridis colour scale across its full-window panels. The crowded example uses an inverse hyperbolic sine stretch to keep the precursors visible. The overview enlarges the residual profile vertically. The 17–29 ms close-up uses its own linear residual scale.

## Two-pulse installation check

[Observation](two-pulse.npz) · [Follow the one- and two-component fits](https://immortalari.github.io/burst-surveyor/#two-pulse)

The original [quick example](../src/burstsurveyor/example.py) remains available through `burstsurveyor example two-pulse.npz`. The best single-component trial leaves the second pulse near 490 MHz in its residual. The selected fit recovers 24.49 and 36.58 ms for injected centres of 24.50 and 36.50 ms. The walkthrough displays both trials relative to the final channel baselines.

![Two-pulse installation check with the selected model and residual.](two-pulse-fit.png)

```sh
burstsurveyor fit examples/two-pulse.npz example-run --workers 1
burstsurveyor verify example-run
python examples/render_synthetic_examples.py example-run
```

The renderer checks the input checksum, status, component count, scattering choice and both gains against [expected.json](expected.json).
