# Using burst surveyor

## Installation

Use a fresh environment with standard 64-bit CPython 3.12 through 3.15. Install from PyPI and check the default burst exporter.

```sh
python -m pip install burst-surveyor
python -m burstsurveyor doctor
```

The [GitHub releases](https://github.com/ImmortalAri/burst-surveyor/releases) include tested dependency constraints and the optional FitBurst wheel. For the current release, install the default package with these constraints.

```sh
python -m pip install -c https://github.com/ImmortalAri/burst-surveyor/releases/latest/download/constraints.txt burst-surveyor
```

Folded pulsars, experimental spectral modes and reference exports require FitBurst. Install the optional dependencies with the FitBurst wheel from the same release.

```sh
python -m pip install -c https://github.com/ImmortalAri/burst-surveyor/releases/latest/download/constraints.txt "burst-surveyor[fitburst]" https://github.com/ImmortalAri/burst-surveyor/releases/latest/download/fitburst-0.1.0-py3-none-any.whl
python -m burstsurveyor doctor --exporter fitburst
```

From a source checkout, use `python -m pip install -c constraints.txt .` to run that revision. Use `python -m pip install -c constraints.txt --find-links vendor ".[fitburst]"` for both exporters.

## Fit an observation

For a directory, `fit` and `prepare` size the worker pool from the pending observations, CPU allocation and available memory. Use `--workers N` to set a process limit. Each fit uses one numerical thread.

```sh
burstsurveyor example two-pulse.npz
burstsurveyor fit two-pulse.npz run
burstsurveyor verify run
```

The default mode fits dedispersed bursts without periodic wrapping. Supply one [NPZ file](reference.md) or a directory of NPZ files and a new output directory. To resume an interrupted run, repeat the original command with `--resume`.

The bounded fit requires a larger gain to add a component near another arrival. Use `--unpenalized-refinement` with `fit` or `prepare` to use the earlier, more sensitive rule. New bounded runs record the choice in `results.json` under `refinement_mode`. [False splits and weak-pair recovery](validation.md#component-counts)

`run/results.json` contains one entry per observation. For an exported fit, the entry gives the component count, scattering model, fit scores and path to the prediction NPZ. Modeled intensity is `prediction + baseline[:, None]` on the original pixels. An entry without an export records the status and reasons. The [reference](reference.md#export) describes the arrays and units.

For the bundled example, the two-component reconstruction is shown in the [fit gallery](../examples/README.md#bundled-two-pulse-example). To plot the exported fit from this run, use the event ID from `results.json`.

```sh
python -m burstsurveyor plot run --event 179014e0591b80d892ece0ac --input two-pulse.npz --out two-pulse-fit.png
```

## Folded pulsar profiles

For a profile covering one complete rotation, include the period in seconds as `period_s` in the acquisition metadata and select [pulsar mode](selection.md#pulsar-profiles).

```sh
python -m burstsurveyor fit folded-profile.npz pulsar-run --mode pulsar
```

## Figures and residuals

To generate figures and screen the residuals as part of a fit, use `prepare` with a new working directory.

```sh
python -m burstsurveyor prepare two-pulse.npz review-run
```

Open `review-run/review/review.html` to inspect the observed spectrum, pulse profile, fitted reconstruction and residuals. In bounded mode, `prepare` can test one additional component per event when a peak is missing from the fit and leaves positive residuals in both channel folds. The queue shows the selected reconstruction after the follow-up. The initial fit is in `review-run/fit`. Resume interrupted preparation with the same arguments and `--resume`.

For a completed `fit` run, [triage](review-queue.md#existing-runs) generates a review queue without refitting. To record inspection decisions and produce `report.csv` and `report.json` for a prepared run, follow the [review procedure](review-queue.md#record-an-inspection). Observations and generated reports stay local.

## Scores and interpretation

In `results.json`, `gain` is the decrease in weighted squared error relative to a constant intensity per channel. `rms_gain` uses alternate RMS weights. The [catalog validation](validation.md#reconstruction) divides the decrease by the baseline error on the common comparison pixels. A bounded rescue requires temporal evidence, a separate channel check and improvement in both scores on the exported pixels.

Components can overlap, and their count is not a count of physical pulses. Width, residual DM, scattering and intrinsic shape can trade off, so retaining a reconstruction does not establish unique physical parameters or calibrated uncertainties. Human fits are useful comparisons, not definitive ground truth.

## Further details

- [Input format and exported arrays](reference.md)
- [Review priorities and triage of existing runs](review-queue.md)
- [Pulsar and experimental selection modes](selection.md)
