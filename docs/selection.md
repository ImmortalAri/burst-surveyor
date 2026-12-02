# Selection modes

`fit` and `prepare` use `--mode bounded` by default. In this mode, `prepare` permits at most one temporal rescue per event when the residual evidence justifies it. All modes preserve rejected trials and enforce resource guards.

## Default burst search

For the equations, thresholds and a worked two-pulse fit, see the [methods walkthrough](methods.md).

1. **Find starting regions.** Subtract each usable channel’s median, scale by its estimated noise and clip extreme values for peak finding. Form full-, half- and quarter-band time profiles and smooth each over several widths. Keep up to three peaks separated in time. Their locations, smoothing widths and contributing channels supply the starting estimates. If this search finds no region, a sufficiently strong template match can still seed a fit.
2. **Fit competing explanations.** Start with one Gaussian per region and fit the components jointly, allowing each spectrum to vary in slope and curvature. Repeat with a shared scattering timescale. When discovery finds several regions, also try a single scattered component at the strongest region. These trials let a scattering tail compete with a later component. A coherent positive residual can seed an additional component.
3. **Compare on the observed pixels.** Initial optimization can group channels for speed. Score each trial on the original usable pixels, with the same baseline and channel weights. The gain is the decrease in weighted squared error from adding the model. Rank the initial trials by gain minus a penalty for each component parameter and the optional scattering parameter. Among trials within the configured tolerance of the best penalized score, choose the one with the fewest parameters. Bounded refinement can test further temporal or spectral structure. At each stage, a more complex candidate must improve on the simpler fit selected so far under both channel-noise estimates. Adding a component close to another arrival requires a larger improvement. Use `--unpenalized-refinement` for the earlier near-tie rule. [Thresholds and stopping rules](methods.md#choosing-a-model-and-deciding-when-to-stop)

4. **Test fewer temporal pulses.** When the bounded fit uses several terms, the default jointly refits smaller models from merged arrivals and from removal of the weakest in-window terms. The comparison allows the pulse amplitude to vary with radio frequency and checks predictions on held-out time bins. Replicated peaks, independently supported arrivals and localized residuals can veto a reduction. The primary receipt records the decisions under `bounded_review.temporal_selection`. [Count selection](methods.md#checking-whether-fewer-pulses-suffice)

5. **Check the exported model.** By default, burst surveyor integrates its selected model over the observed time bins and checks the saved prediction on the observation grid. A reduced fit must also pass the peak, residual and gain checks on its exported pixels. If this check fails, the exporter replays the original fit and records the rejected reduction. Use `--exporter fitburst` to request the optional FitBurst reference export. In `results.json`, follow `primary_receipt` for the starting regions, trial scores and selected parameters, and `native_receipt` for the export checks.

## Pulsar profiles

Use `--mode pulsar` for one complete folded rotation. Acquisition metadata must contain a positive `period_s` matching `data_full.shape[1] * res_time` within relative tolerance 1e-9. Cropped pulses and multiple rotations are not supported by this mode.

Varying channels remain usable after subtracting the mean of each folded profile. A feature crossing phase zero continues at the other end of the same rotation.

The model sums bin-integrated Gaussian or scattered profiles across rotations, including tails from earlier pulses. Discovery, residual windows, peak checks and component merging use circular coordinates. An internal phase origin makes initialization and noise screening consistent under integer rotations without cropping or interpolation. Exported pixels, arrival times and trial records return to the original phase. Native export independently checks the reconstruction using translated upstream FitBurst profiles.

The calibrated extra-component penalty applies only to bounded FRB fits. Pulsar mode uses its circular search and compares zero and nonzero scattering at proposed component counts, starting with the current model's count. Merging nearby terms is allowed only when the reconstruction and peak-coverage checks pass. Scattering is never forced to be positive.

A coarse nuisance-parameter profile reports scattering as conditionally constrained, a conditional upper limit, or ambiguous. It uses a fixed component count and estimated noise; its nominal intervals are not calibrated physical confidence intervals. Incomplete searches remain ambiguous. A zero-scattering selection does not establish physical absence.

One scattering timescale is shared across components, with frequency exponent fixed at -4. Intrinsic shapes are Gaussian, with no independent rise-time parameter. Component count and time resolution affect widths, arrival times, DM and scattering; broad terms can absorb baseline variation. Inspect the reconstruction and residuals before interpreting those parameters.

## Experimental spectral models

`--mode combined` compares smooth spectra with profiled nonnegative channel amplitudes. It fits geometry and amplitudes before held-time evaluation, then chooses a simpler eligible model when predictive support permits. Simplification cannot discard replicated observed peaks or materially worsen replicated positive residuals. Native-grid acceptance is still required.

`--mode scintillation` uses flexible spectral amplitudes and predictive temporal selection without the combined peak-coverage search. Fewer terms can reflect spectral flexibility rather than fewer physical pulses. Held-time checks are conditional on full-data screening, not independent experiments.

## Opt-in rescue routing

Run the experimental `route-rescue` command on a completed, verified bounded fit and its original NPZ. It uses the residual to choose at most one follow-up. It can add a component for an isolated missing peak, jointly refit multiple missed peaks, or refit spectral amplitudes at fixed timing on a shared grid.

Rescue routing reads the refinement policy and exporter from the original bounded run. A proposed rescue has its own held-out channel checks. Temporal rescues use the original exporter. The fixed-timing spectral route uses FitBurst for per-channel amplitudes.

The command writes a route and decision receipt in a separate output directory. A `candidate` covers the supported peaks on the exported grid, improves both weighted losses on that grid, and passes both held-out channel checks using alternating eight-channel blocks. A `review` result passes the export checks and needs inspection of its held-out evidence. A `retained` result keeps the stock fit as the selected outcome. Peak discovery uses the observation. Each held-out check tests whether parameters fitted on one set of channels improve predictions on the other.

The [bundled synthetic rescue example](../examples/README.md#bundled-rescue-example) demonstrates an accepted joint refit of two blended peaks.

## Follow-ups and interrupted runs

Pulsar and experimental spectral modes use internal searches and do not support external `challenge` requests. Leave persistent ambiguity marked `review`; do not repeatedly add components until residuals become quiet.

If memory admission fails in pulsar mode, the run remains incomplete and resumable. Retry the identical command with `--resume` once RAM is available. Completed fits are reused; do not relax the memory guard.
