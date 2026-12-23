# Validation of default burst fitting

All measurements here use synthetic input and the internal renderer. `4d09d0d` is the original baseline. `48ffb4e` introduced the spectral comparison and removed rescue routing. The current revision adds flexible geometry screening, pooled spectra, a noise allowance for faint bursts, correlation-aware folds and constrained native refinement. See [methods](methods.md).

## Stress tests after review

The [generator](../validation/stress.py) uses eight noise realizations per condition, distinct from three development draws. These eight were fresh for `1090c07`. The follow-up scattering and fold checks reuse them as regression tests. Signal and shape are fixed within each condition. The primary has a 2 ms intrinsic Gaussian width, residual DM of 0.05 pc cm⁻³, and usually a signal-to-noise ratio of 65. Strength here is the norm of a noiseless component in units of independent pixel noise. Adding correlated noise changes effective detectability.

A success requires the correct count and a fitted 600 MHz Gaussian centre within **both** two bins and 45% of the nearest true separation for every arrival. The windows are disjoint. Extra terms fail the test. Both versions exported all 128 observations.

| Correct count and all arrivals localized | Events | `48ffb4e` | Current |
| --- | ---: | ---: | ---: |
| Two-lobed spectrum plus smooth pulse 23 ms later | 8 | 0 | 8 |
| Two-lobed single, 6 ms scattering | 8 | 2 | 8 |
| Two-lobed single, strength 35, 64 channels | 8 | 5 | 7 |
| Same strength, 1,024 channels | 8 | 0 | 6 |
| Smooth single, white noise, 512 channels | 8 | 8 | 8 |
| Same, channel AR(1) coefficient 0.5 | 8 | 3 | 4 |
| Same, shared noise with standard deviation 0.35 | 8 | 3 | 3 |
| Smooth single, strength 10 | 8 | 7 | 8 |
| Shared-spectrum pairs | 32 | 13 | 13 |
| Distinct-band pairs | 32 | 31 | 31 |
| **Total** | **128** | **72** | **96** |

Pairs have separations of 1.75 or 2.5 intrinsic widths and secondary strengths of 8 or 18. Neither revision localized both arrivals with the correct count for any of the eight weakest, closest shared-spectrum pairs. Common-mode fluctuations can appear in both folds despite blocking. The results provide little evidence for better recovery under correlated noise.

Exact counts rose from 80 to 103. Overcounts fell from 36 to 12 and undercounts rose from 12 to 13. Both localized 180 of 200 individual arrivals when extra terms were allowed. Median relative signal error rose from 0.068 to 0.079, while the 95th percentile fell from 0.313 to 0.274. False nonzero tails rose from 12 to 15 of 120, with only one at least a bin long in either version. The intermediate revision `1090c07` had 16. Ten of the current 15 came from forward fits that were never reduced. [Detailed stress results](../validation/stress-results.json) report all 16 conditions separately.

One additional 4,096 × 2,048 array contained a single strength-80 two-lobed pulse. The old reduction passed the count comparison but failed the gain check at export, giving two terms. The pooled fit at `1090c07` exported one term with a spurious 0.39 ms tail and residual DM of −0.016 pc cm⁻³. Its scattered warm start gained 4.73 over the zero-tail fit, below the paired noise scale of 5.02. Requiring the tail to clear both that scale and the four-unit minimum recovered one unscattered pulse at 999.99 bins (truth 1,000) with residual DM +0.053 pc cm⁻³ (truth +0.050). Relative signal error was 0.13, compared with 0.06 for the old two-term reconstruction. This one case motivated the check.

## Earlier 130 injections

This suite originally used fresh test seeds after initial development. It informed the later review and is now a regression set. Each cell gives **exact counts / exact counts with every arrival localized**. There are ten draws per row. No fits were unresolved.

| Injection | `4d09d0d` | `48ffb4e` | Current |
| --- | ---: | ---: | ---: |
| Smooth single | 10 / 10 | 10 / 10 | 10 / 10 |
| Spectral ripple | 0 / 0 | 10 / 10 | 10 / 10 |
| Two bright bands, one arrival | 0 / 0 | 10 / 10 | 10 / 10 |
| Scintillation-like intensity | 3 / 3 | 9 / 9 | 10 / 10 |
| Low signal-to-noise single | 7 / 6 | 6 / 6 | 10 / 10 |
| Scattering | 10 / 10 | 10 / 10 | 10 / 10 |
| Intra-channel dispersion | 5 / 0 | 3 / 0 | 3 / 0 |
| Masked channels and outlier | 9 / 9 | 9 / 9 | 9 / 9 |
| Separated pair | 10 / 10 | 10 / 10 | 10 / 10 |
| Overlapping pair | 10 / 10 | 10 / 10 | 10 / 10 |
| Overlapping pair in different bands | 10 / 10 | 10 / 10 | 10 / 10 |
| Weak secondary | 10 / 10 | 9 / 9 | 9 / 9 |
| Triple | 5 / 5 | 9 / 9 | 9 / 9 |
| **Total** | **89 / 83** | **115 / 112** | **120 / 117** |

Compared with the original, overcounts fell from 41 to 10, including a drop from 36 to 8 splits among 80 singles. Neither returned too few terms, yet only 183 and 186 of 190 arrivals were localized, respectively, allowing extra terms. All three revisions failed the joint test on **every** severely smeared injection.

### Parameters, residuals and resources

Entries give medians and 95th percentiles. Arrival and intrinsic Gaussian width use localized pairs, even for overcounts. Their denominators differ. Residual DM uses all events. All ten true scattering tails were selected. Nonzero tails were chosen in 19 then 13 of 120 unscattered examples, with 10 then 9 at least one bin long.

| Quantity | `4d09d0d` | Current |
| --- | ---: | ---: |
| Absolute arrival error (ms) | 0.078 / 0.443 | 0.078 / 0.461 |
| Absolute width error (ms) | 0.066 / 0.446 | 0.063 / 0.429 |
| Absolute residual DM error (pc cm⁻³) | 0.0168 / 0.2555 | 0.0126 / 0.1685 |
| Absolute scattering error (ms) | 0.210 / 0.591 | 0.210 / 0.587 |
| Relative signal error | 0.059 / 0.458 | 0.068 / 0.198 |
| Normalized residual RMS | 0.995 / 1.034 | 0.993 / 1.018 |
| Maximum absolute band-summed residual | 2.735 / 3.560 | 2.731 / 3.549 |
| Fit wall time (s) | 0.453 / 0.897 | 0.616 / 2.332 |
| Fit with export (s) | 0.511 / 0.951 | 0.683 / 2.467 |

Relative signal error is the norm of the prediction error after removing each channel mean divided by the norm of the raw noiseless signal on retained channels. For residual diagnostics, centre each channel and divide by its median absolute first difference divided by 0.95387255, omitting zero scales. Take the largest absolute time sample of the sum across channels divided by the square root of their number. This maximum depends on search length and correlation.

The optimizer reached a gradient or small-gain stop in 120 then 128 events. The remainder hit the iteration limit. Active bounds occurred in 7 then 0. Maximum worker peak working set was 105.9 then 105.7 MiB. Timing includes input loading and excludes process startup and scoring against truth. Each run used two persistent workers with one numerical thread each on Windows, CPython 3.12.14 and pinned dependencies on a Ryzen 5 5600X with 32 GiB RAM. The rerun shared the machine with heavy concurrent jobs. The wall times record the individual sessions. Use the interleaved comparison below to estimate speed changes at comparable load.

[The generator](../validation/injections.py) uses SciPy Gaussian and exponentially modified Gaussian CDFs independent of burst surveyor's pulse code. It integrates 144 one-millisecond bins in 64 channels from 400 to 800 MHz. Primary widths range from 1.7 to 2.6 ms, residual DM from −0.16 to 0.16 pc cm⁻³ and positive scattering times from 5 to 9 ms at 600 MHz. Typical primary and weak strengths are 65 and 10. Simulations add random baselines. Scintillation uses the squared modulus of a smoothed Gaussian field. The smear test averages 64 sub-channel delays across 6.25 MHz at 35 pc cm⁻³ plus residual DM. [Full results](../validation/results.json) compare the original with the current revision.

## Historical 100-injection challenge

[This generator](../validation/legacy.py) reproduces older examples with 48 channels, a shared noise term and sub-bin sampling offsets in half the observations. These were available during development. The scoring convention is the same.

| Case | Events | `4d09d0d` | `48ffb4e` | Current |
| --- | ---: | ---: | ---: | ---: |
| Smooth | 20 | 19 / 19 | 20 / 20 | 20 / 20 |
| Patchy | 20 | 15 / 14 | 18 / 17 | 19 / 18 |
| Separated | 20 | 19 / 19 | 18 / 18 | 19 / 19 |
| Close, weak pair | 28 | 16 / 11 | 10 / 8 | 10 / 8 |
| Triple | 12 | 9 / 9 | 11 / 11 | 10 / 10 |
| **Total** | **100** | **78 / 72** | **77 / 74** | **78 / 75** |

Overcounts fell from 10 to 6 to 4 while undercounts rose from 12 to 17 to 18. The close pairs have separations of 3.2 to 6.1 ms. Count agreement can hide missed neighbors when two fitted terms describe the brighter pulse.

## Reproduce the comparisons

From the Git checkout in a fresh environment, create detached source trees and fresh trial directories. The [archived Catalog 2 timing protocol](data/v0.2.0-timing-injections.zip) concerns a different release and is unnecessary here.

```sh
python -m pip install -c constraints.txt . pytest
python -m pytest -q
git worktree add --detach ../surveyor-base 4d09d0dbc026316af3a471d25f4edfd14a84f36a
git worktree add --detach ../surveyor-review 48ffb4ecbe735236b758fccb72ea0e98b4099e12
python validation/injections.py ../trial test
python validation/legacy.py ../legacy
python validation/stress.py ../stress test
python validation/stress.py ../large large
```

Run the following Python snippet from the same directory. The logs use the same interpreter and dependencies. Remove `"large"` from the loop to skip the resource-intensive example. Measurements refuse to overwrite logs.

```python
import os
from pathlib import Path
import subprocess
import sys

sources = {"base": "../surveyor-base", "previous": "../surveyor-review", "current": "."}
for suite in ("trial", "legacy", "stress", "large"):
    folder = Path("..") / suite
    for name, root in sources.items():
        if suite in ("stress", "large") and name == "base":
            continue
        source = Path(root).resolve() / "src"
        assert (source / "burstsurveyor").is_dir()
        subprocess.run(
            [sys.executable, "validation/measure.py", folder / "cases.csv",
             folder / f"{name}.jsonl", "1" if suite == "large" else "2"],
            env=dict(os.environ, PYTHONPATH=str(source)), check=True,
        )
```

```sh
python validation/summarize.py ../trial/cases.csv ../trial/base.jsonl ../trial/current.jsonl
python validation/summarize.py ../trial/cases.csv ../trial/previous.jsonl ../trial/current.jsonl
python validation/legacy.py ../legacy --score ../legacy/base.jsonl ../legacy/previous.jsonl ../legacy/current.jsonl
python validation/summarize.py ../stress/cases.csv ../stress/previous.jsonl ../stress/current.jsonl
python validation/summarize.py ../large/cases.csv ../large/previous.jsonl ../large/current.jsonl
```

For a timing check, `python validation/interleave.py ../trial/cases.csv ../surveyor-review . ../trial/interleaved.jsonl` runs a fixed sample of 24 in alternating order, one event at a time. Use trusted inputs. Logs can include paths and fit parameters. The small samples, known simulation families and simplified noise models cannot establish population completeness.
