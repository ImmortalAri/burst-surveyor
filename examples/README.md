# Synthetic burst gallery

[Open the interactive gallery](https://immortalari.github.io/burst-surveyor/) or open `docs/index.html` in a browser from the checkout. Use **Next** to step through the first burst or choose a view from the menu. Select another burst to compare its observation, fit and residual.

These are selected illustrations. For recovery rates and failure modes across noise draws, see the [validation study](../docs/validation.md). All times in the tables are Gaussian centres at 600 MHz, before scattering. Maxima in a frequency average can occur later.

## A shoulder on a broad pulse

[Step through the fit](https://immortalari.github.io/burst-surveyor/#knife-edge) · [Original observation](events/knife-edge.npz) · [Fainter observation](events/knife-edge-faint.npz) · [Compare both fits](https://immortalari.github.io/burst-surveyor/#knife-edge-detail)

A sharp spike precedes a narrow pulse on the leading edge of a much broader one. The pulse at 479 MHz has a long scattering tail that runs into the last peak. The injected residual dispersion measure is +0.280 pc cm⁻³ and the scattering time is 1.15 ms at 600 MHz.

| Spectral peak (MHz) | Injected centre (ms) | Fitted centre (ms) | Injected σ (ms) | Fitted σ (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 713 | 8.75 | 8.76 | 0.32 | 0.34 |
| 704 | 15.50 | 15.54 | 0.62 | 0.63 |
| 600 | 19.50 | 19.51 | 2.62 | 2.62 |
| 479 | 29.50 | 29.49 | 0.66 | 0.66 |
| 675 | 39.00 | 39.01 | 1.43 | 1.43 |

![The observed profile, a four-component trial and the selected five-component fit. The shaded components overlap at the shoulder and again at late times.](knife-edge-fit.png)

The walkthrough shows selected trials from one search. For three and four components, it displays the saved trial with the largest gain under the primary weights. Both use the final channel baselines as the display zero. The first trial misses the pulse near 479 MHz. The second recovers it but misses the shoulder near 704 MHz.

The dotted line above shows that four-component trial. It puts a broad peak at 19.10 ms. The selected fit adds a narrow component at 15.54 ms and moves the broad one to 19.51 ms. It reaches the iteration limit, so `review` flags it as `budget_limited`.

For the second observation we reduced only the unscattered height of the 704 MHz pulse from 6.10 to 6.00. Both use seed 427 for identical noise and channel offsets. The five-component trial still improves both scores, but the improvement under the alternate noise weights falls below the [selection threshold](../docs/methods.md). The [four-component fit](knife-edge-faint-fit.png) leaves a `residual_peak` of 7.10, up from 1.87. These numbers apply to this selected pair.

![Zoom from 11 to 25 ms. In the 650–750 MHz band the missed pulse appears in the residual on the right.](../docs/figures/knife-edge-views/detail.png)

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

[The generator](make_bursts.py) integrates Gaussian or exponentially modified Gaussian profiles over each sample using SciPy. It adds seeded Gaussian noise. All cases except the crowded burst include a random constant in each channel. The five inputs contain only the noisy intensity array and grid metadata. To regenerate them separately, run `python examples/make_bursts.py fresh-inputs`.

The dark steps show the inverse-variance weighted channel mean after subtraction of the fitted channel baselines. The dashed orange curve shows the fit on the same time bins. The shaded curves in the detailed overviews show individual components of the default internal model. The renderer checks their sum against the saved prediction. The residual is the observation minus the selected signal. The purple strip in each overview uses its own vertical scale.

Each event shares a viridis scale across its full-window spectra. The crowded example uses an inverse hyperbolic sine stretch to keep the precursors visible. Its 17–29 ms close-up has its own linear residual scale. The two shoulder close-ups share a single linear residual scale and show only 650–750 MHz in both the profiles and the spectra.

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
