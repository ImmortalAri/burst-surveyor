# Validation of default burst fitting

The comparison uses the unchanged code at `4d09d0d` and this revision with the internal renderer. All results here use synthetic data. The [methods](methods.md) explain what the conditional count comparison can establish. The test suite also checks derivatives, input failures, determinism, batch recovery and integrity of exported predictions.

## Recovery on 130 new injections

There are ten independent noise and parameter draws per row. Each cell is **exact component count / exact count with every arrival localized**, out of ten. A fitted 600 MHz Gaussian centre must fall within two time bins of the injected centre and within 45% of the distance to its nearest true neighbor. These windows cannot overlap. The second test excludes extra, missing and misplaced terms.

| Injection | Before | After |
| --- | ---: | ---: |
| Smooth single | 10 / 10 | 10 / 10 |
| Spectral ripple | 0 / 0 | 10 / 10 |
| Two bright frequency regions, one arrival | 0 / 0 | 10 / 10 |
| Scintillation-like intensity | 3 / 3 | 9 / 9 |
| Low signal-to-noise single | 7 / 6 | 6 / 6 |
| Scattering | 10 / 10 | 10 / 10 |
| Intra-channel dispersion | 5 / 0 | 3 / 0 |
| Masked channels and outlier | 9 / 9 | 9 / 9 |
| Separated pair | 10 / 10 | 10 / 10 |
| Overlapping pair | 10 / 10 | 10 / 10 |
| Overlapping pair in different bands | 10 / 10 | 10 / 10 |
| Weak secondary | 10 / 10 | 9 / 9 |
| Triple | 5 / 5 | 9 / 9 |
| **Total** | **89 / 83** | **115 / 112** |

Both runs exported all 130. Overcounts fell from 41 to 15, including a drop from 36 to 13 splits among 80 singles. Neither run returned too few terms, yet only 183 and 186 of 190 arrivals were localized, respectively, allowing extra terms. The two-band result applies to this brightness, delay and bandwidth range. Both versions failed the joint test on **every** strongly smeared injection.

### Parameters and residuals

Entries give the median and 95th percentile. Arrival and intrinsic Gaussian width errors use localized pairs only, even in overcounted events. Their denominators differ between runs. Residual DM uses all events. Scattering error uses the ten positive injections, all selected in both runs. A nonzero tail was chosen in 19 then 12 of 120 unscattered examples. Of these, 10 then 9 were at least one bin long.

| Quantity | Before | After |
| --- | ---: | ---: |
| Absolute arrival error (ms) | 0.078 / 0.443 | 0.065 / 0.567 |
| Absolute width error (ms) | 0.066 / 0.446 | 0.068 / 0.442 |
| Absolute residual DM error (pc cm⁻³) | 0.0168 / 0.2555 | 0.0125 / 0.1957 |
| Absolute scattering error (ms) | 0.210 / 0.591 | 0.210 / 0.591 |
| Relative signal error | 0.059 / 0.458 | 0.067 / 0.299 |
| Normalized residual RMS | 0.995 / 1.034 | 0.993 / 1.019 |
| Maximum absolute band-summed residual | 2.735 / 3.560 | 2.730 / 3.549 |
| Fit wall time (s) | 0.453 / 0.897 | 0.354 / 0.587 |
| Fit with export (s) | 0.511 / 0.951 | 0.422 / 0.677 |

The relative signal error is the norm of the prediction error after removing each channel mean, divided by the norm of the noiseless injection on retained channels. Median error increased despite better count recovery. For residual diagnostics, centre each channel and divide by its median absolute first difference divided by 0.95387255, omitting zero scales. Take the largest absolute time sample of the sum across channels divided by the square root of their number. This maximum depends on search length and correlation.

The optimizer reached its gradient or small-gain stop in 120 then 128 events. The remainder hit the iteration limit. Active bounds occurred in 7 then 1. Maximum recorded worker peak working set was 105.9 then 105.7 MiB. Timing includes input loading, excludes process startup and scoring against truth, and uses two persistent workers with one numerical thread each. The machine ran Windows, CPython 3.12.14 and the pinned dependencies on a Ryzen 5 5600X with 32 GiB RAM. Other work shared the machine. Compare wall times on the same hardware and load.

### Design and limitations

[The generator](../validation/injections.py) uses SciPy Gaussian and exponentially modified Gaussian CDFs independent of Surveyor's pulse code. It integrates 144 one-millisecond bins in 64 channels from 400 to 800 MHz. Primary widths range from 1.7 to 2.6 ms, residual DM from −0.16 to 0.16 pc cm⁻³ and injected positive scattering times from 5 to 9 ms at 600 MHz. Component norms in units of independent pixel noise are 65 for a typical primary and 10 for a weak pulse. The simulations add random constant baselines. Scintillation uses the squared modulus of a smoothed Gaussian field. The smear test averages 64 sub-channel delays across 6.25 MHz at 35 pc cm⁻³ plus residual DM.

The `dev` and `audit` splits informed development. In particular, the audit exposed false tails when reductions inherited scattering without a competing zero-tail fit. The table uses fresh `test` draws, seeds `1000 * case_index + 700` through `+709`, after choosing the rule. The injection families were known. Ten examples per family cannot establish population completeness, performance on real interference or calibrated parameter errors.

## Earlier 100-injection challenge

[This separate generator](../validation/legacy.py) reproduces an older regression sample with 48 channels, a shared noise term and sub-bin sampling offsets in half the examples. These cases were available during development. Use the same localization test. Pooling the two suites would hide a loss of sensitivity.

| Case | Events | Before | After |
| --- | ---: | ---: | ---: |
| Smooth | 20 | 19 / 19 | 20 / 20 |
| Patchy | 20 | 15 / 14 | 18 / 17 |
| Separated | 20 | 19 / 19 | 18 / 18 |
| Close, weak pair | 28 | 16 / 11 | 10 / 8 |
| Triple | 12 | 9 / 9 | 11 / 11 |
| **Total** | **100** | **78 / 72** | **77 / 74** |

Overcounts fell from 10 to 6 while undercounts rose from 12 to 17. The close pairs have separations of 3.2 to 6.1 ms with the weaker pulse often inside the first pulse's envelope. Treat secondary-component completeness as an open question.

## Reproduce the comparison

From the Git checkout in a fresh environment, create a detached baseline and two new trial directories. The [archived Catalog 2 timing protocol](data/v0.2.0-timing-injections.zip) concerns a different release and is unnecessary here.

```sh
python -m pip install -c constraints.txt . pytest
python -m pytest -q
git worktree add --detach ../surveyor-base 4d09d0dbc026316af3a471d25f4edfd14a84f36a
python validation/injections.py ../trial test
python validation/legacy.py ../legacy
```

Run this Python snippet from the same directory. It uses each source tree with the same interpreter and dependencies. Timings and memory will vary. The measurement script refuses to overwrite a log.

```python
import os
from pathlib import Path
import subprocess
import sys

for folder in (Path("../trial"), Path("../legacy")):
    for name, root in (("before", Path("../surveyor-base")), ("after", Path("."))):
        source = root.resolve() / "src"
        assert (source / "burstsurveyor").is_dir()
        subprocess.run(
            [sys.executable, "validation/measure.py", folder / "cases.csv",
             folder / f"{name}.jsonl", "2"],
            env=dict(os.environ, PYTHONPATH=str(source)), check=True,
        )
```

```sh
python validation/summarize.py ../trial/cases.csv ../trial/before.jsonl ../trial/after.jsonl
python validation/legacy.py ../legacy --score ../legacy/before.jsonl ../legacy/after.jsonl
```

[Full test-split results](../validation/results.json) include counts by family, errors, stopping reasons and timing. For a separate timing check, `python validation/interleave.py ../trial/cases.csv ../surveyor-base . ../trial/interleaved.jsonl` runs a fixed sample of 24 in alternating order, one event at a time. Use only trusted local data. Logs can contain file names and fit parameters.
