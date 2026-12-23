# Input and output reference

## NPZ input

`data_full` is a real numeric array of dedispersed intensity with shape (channels, time bins). Both dimensions must exceed 20. A nonfinite sample or constant row excludes its channel. At least six usable channels and positive noise estimates are required. A varying channel can have zero mean. The NPZ and expanded intensity member are each limited to 160 MiB.

Use a scalar JSON string for `metadata` (64 KiB maximum). The reader also supports a restricted subset of legacy scalar dictionaries.

```python
import json
import numpy as np

# intensity has 64 rows from 400 to 800 MHz and 1 ms samples
grid = dict(res_time=0.001, res_freq=6.25, freqs_bin0=400.,
            times_bin0=0., is_dedispersed=True)
np.savez("observation.npz", data_full=intensity, metadata=json.dumps(grid))
```

| Field | Convention |
| --- | --- |
| `res_time` | Positive bin duration in seconds |
| `res_freq` | Signed channel width in MHz |
| `freqs_bin0` | First channel edge in MHz. Channel `i` has centre `freqs_bin0 + (i + 0.5) * res_freq`. |
| `times_bin0` | Acquisition origin in seconds, preserved separately from the relative time axis |
| `is_dedispersed` | Must be true. Input dispersion correction is not inferred. |
| `period_s` | Required in pulsar mode. One rotation must equal the number of time bins times `res_time` within relative tolerance 1e-9. |

## Channel timing

Only bounded mode accepts a top-level `channel_time_offset_s` vector with one finite float per channel. Omission gives a shared grid. Sample `j` in channel `i` is evaluated at `j * res_time + channel_time_offset_s[i]` relative to nominal sample zero. A positive offset means later sampling. Supply residual sampling offsets after the applied delay correction. The initial profile search still combines samples by bin index. Large inter-channel offsets can hide a pulse before fitting, so use this field for sub-bin timing corrections. See [CHIME/FRB Catalog 2, Appendix A](https://arxiv.org/html/2601.09399#A3).

## Export

The run manifest records input hashes, method sources and dependency versions. Each entry of `results.json` points to a primary search record, a native export record and, for a provisional fit, the prediction NPZ. Use `burstsurveyor schema results` for the summary schema.

- `components` counts terms in the exported model. `bounded_review.temporal_selection` in the primary record gives the forward count and the result of the conditional comparison when attempted. `rejected_reduction` in the native record indicates that export reverted to the forward model. Each comparison records the candidate gains and the selected spectrum where applicable. A failed model check during search can lead to another comparison at an intermediate count. Inspect `trials` for `native_guard` and `refit_profile_loss`. An incomplete comparison leaves the count uncertain.
- `gain` and `rms_gain` are decreases in weighted squared error versus a constant per channel. They use off-burst and all-bin variance respectively. `residual_peak` is a searched window score for the primary geometry before any export-only amplitude adjustment. Use `diagnose` for checks on the stored prediction. None is a detection probability.
- `prediction` contains signal only. Add `baseline[:, None]` to compare to raw data. Use `channel_mask` or `channels` to select valid rows. `variance`, `rms_variance` and `offburst_time_mask` describe the fit weights. `frequency` is in MHz and `time_s` starts at zero. Add `channel_time_offset_s` when present.
- `fitburst_parameters` uses the pinned renderer's parameter convention for both exporters. `arrival_time` gives pre-scattering Gaussian centres in seconds at 600 MHz. `burst_width` is Gaussian sigma in seconds. `dm` is residual DM in pc cm⁻³. `scattering_timescale` is in seconds at 600 MHz. Pulsar arrivals are wrapped onto the input rotation.
- When `spectral_model` is `channel-amplitudes-v1`, amplitude, spectral index and running in `fitburst_parameters` are **unit-template placeholders**. Use the NPZ `channel_amplitudes` array in `channels` order, with one column per term. For a pooled fit, `band_count` in the primary selected row gives the number of nearly equal groups in usable-channel order. The coefficients repeat within groups. These are coefficients of bin-integrated unit-fluence templates. Multiply by `res_time` for fluence in intensity-seconds. There is no absolute flux calibration.

## Resource limits

The default search budgets are 600 evaluations and 250 million estimated native work units initially, 300 and 120 million for sub-band refinement, and 450 and at least 160 million for reduction. For a large array the last work allowance grows to 64 times the usable pixel count if that exceeds 160 million. Even so, at several million pixels a multi-component comparison can exhaust the budget. Check the recorded status and effective limit. Work tracks pixel evaluations with extra weight for multi-component derivatives. The limits are checked between numerical calls. An independent ten-minute watchdog can terminate a stuck bounded stage.

The batch scheduler limits worker count by CPU allocation, pending observations and estimated memory. Explicit `--workers N` still enforces memory admission. Linux cgroup limits are considered when visible. Each worker limits numerical libraries to one thread. Different platforms may produce small differences near decision boundaries.
