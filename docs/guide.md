# Running a fit

## Installation

Use a fresh environment with standard 64-bit CPython 3.12 through 3.15. From the checkout, install the local revision and check the runtime.

```sh
python -m pip install -c constraints.txt .
python -m burstsurveyor doctor
```

To add the optional FitBurst renderer, use the pinned wheel that ships with the source. The default fit does not import FitBurst.

```sh
python vendor/verify.py
python -m pip install -c constraints.txt --find-links vendor ".[fitburst]"
python -m burstsurveyor doctor --exporter fitburst
```

## Fit and inspect

```sh
burstsurveyor example two-pulse.npz
burstsurveyor inspect two-pulse.npz
burstsurveyor fit two-pulse.npz run --workers 1
burstsurveyor verify run
burstsurveyor review run --sample-clean 1
burstsurveyor diagnose run --event 179014e0591b80d892ece0ac --input two-pulse.npz
burstsurveyor plot run --event 179014e0591b80d892ece0ac --input two-pulse.npz --out fit.png
```

Event IDs depend on the filename. For another [observation](reference.md) or a directory of NPZ files, use a fresh output path and read the IDs from `run/results.json`. Keep the original inputs. To continue an interrupted batch, repeat the same fit command with `--resume` using the same inputs, software and worker policy. `verify` checks the recorded files and hashes. It cannot establish fit quality.

The Python entry points are `burstsurveyor.fit(inputs, output, workers="auto")` and `burstsurveyor.verify(output)`. Put calls inside an `if __name__ == "__main__":` guard in scripts that spawn workers.

## Read a result

```python
import json
from pathlib import Path
import numpy as np

run = Path("run")
event = json.loads((run / "results.json").read_text())["events"][0]
if event["status"] != "provisional":
    raise RuntimeError(event["reasons"])
primary = json.loads((run / event["primary_receipt"]).read_text())
native = json.loads((run / event["native_receipt"]).read_text())
print(native["fitburst_parameters"]["arrival_time"])  # seconds from nominal sample zero
print((primary.get("bounded_review") or {}).get("temporal_selection"))
with np.load(run / event["prediction"], allow_pickle=False) as saved:
    model = saved["prediction"] + saved["baseline"][:, None]
    usable = saved["channel_mask"]
```

Check the selected native parameters, off-burst mask, and positive and negative residuals in several bands. A limit or stall can leave a useful provisional model without numerical convergence. Inspect the width and scattering time relative to the bin duration, search for clipped tails and check whether the reference frequency lies inside the emitting band. A low whole-window error can hide substantial local errors. The review flag `reconstruction_requires_extra_terms` indicates that a smaller geometry failed the reconstruction checks during search or export. A clean review queue gives no completeness guarantee.

## Other modes

| Command option | Purpose |
| --- | --- |
| `--exporter fitburst` | Render the bounded solution with a pinned FitBurst build and compare it with the analytic prediction. |
| `--mode pulsar` | Fit exactly one folded period using circular discovery, translated pulse tails and a conditional scattering profile. Requires `period_s`. |
| `--mode scintillation` | Experimental fit with nonnegative amplitudes per channel and component. Predicts held time samples. |
| `--mode combined` | Experimental comparison of smooth and flexible spectra with extra peak checks. |

All four options require the reference installation. Non-default modes require a shared time axis and use time limits. Their candidate sets can depend on machine load. The [validation](validation.md) applies to default burst fits.

## Changes from the previous interface

The supported workflow is `fit`, `verify`, `review`, `diagnose` and `plot`. Automated review sessions, the ranked HTML queue, external challenges, targeted rescue commands and the unpenalized switch were retired. Diagnosis never changes the fit. For plots, diagnosis and exact reproduction of older runs, use the original revision and recorded dependencies. A sealed run can pass integrity verification while its old noise arrays fail the current review grid checks. This branch changes count selection, channel screening, RMS weighting and the possible spectral representation of a bounded result.
