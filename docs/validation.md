# Validation of the default burst fit

## Reconstruction

burst surveyor v0.2.0 and v0.1.1 reconstructed the same 4,455 of 4,464 CHIME/FRB Catalog 2 intensity observations. For 4,445 bursts, we scored both fits and the saved catalog model on identical observed pixels. [Catalog data](https://chime-frb.ca/catalogs/catalog2)

| Fitter | ≥90% of catalog whole-window gain | Higher whole-window gain | Lower on-pulse error | Median on-pulse error reduction |
| --- | ---: | ---: | ---: | ---: |
| v0.2.0 | **4,426/4,441 (99.7%)** | 4,283/4,445 (96.4%) | 4,079/4,386 (93.0%) | 0.0115% |
| v0.1.1 | 3,856/4,441 (86.8%) | 2,753/4,445 (61.9%) | 2,404/4,386 (54.8%) | 0.00137% |

Whole-window gain is the fraction of noise-weighted squared error removed relative to a constant intensity per channel. The 90% threshold applies only to positive catalog gains. On-pulse error uses the same weights within the saved v0.1.1 on-pulse mask. The median includes all 4,386 bursts with on-pulse bins.

### Effect of the v0.5.0 default on Catalog 2

We reran 48 observations drawn from the 256-event timing sample. Both rules used the measured channel times. Each retained at least 90% of the published catalog gain in all 48. Both were within 0.1 percentage point of the catalog gain in 47. The calibrated default used 89 components in total, down from 98. Nine bursts lost one component each. Three fits dropped scattering.

On identical pixels, the median change in weighted residual error was zero. The largest increase was 0.0017% over the whole window and 0.0058% on pulse. One observation had no on-pulse bins. The number of physical pulses in each burst is unknown.

## Component counts

Whole-window gains agreed within 0.1 percentage point for 4,350 of 4,445 v0.2.0 fits (97.9%). Of those fits, 3,093 (71.1%) used a different component count from the catalog.

### Backward pulse selection

The regression fixtures include a simulated Gaussian pulse and a separated pair with structured spectra. The default reduces both to their injected counts and recovers each arrival within half a time sample. A separate blended-pair test checks two arrivals separated by 4.5 time samples. [Count and export regressions](../tests/test_temporal_selection.py) · [Blended-pair regression](../tests/test_bounded_refinement.py)

On 100 fresh injections with 48 channels and 1 ms time bins, exact counts rose from 59/100 in v0.5.2 to 78/100. For singles the change was 20/40 to 34/40, for well-separated pairs 13/20 to 19/20, and for triples 5/12 to 9/12. The weakest cases were pairs with a fainter second pulse 3.2–6.1 bins after the first. Exact counts fell from 21/28 to 16/28 for those pairs, and both arrivals were located in 11/28 with the new rule versus 16/28 with v0.5.2. Arrival matching required a distinct fitted term within the smaller of two bins and 45% of the injected separation. These rates describe this simulation mix.

### v0.5.0 refinement on known-pulse injections

The bounded default in v0.5.0 requires each increase in complexity to improve on the simpler fit selected so far. We tested four penalty weights on the same observations. On measured Catalog 2 grids, the goal was to split at most 12% of injected singles and recover both arrivals in at least 16.5% of weak pairs. Only weight 1.5 met both targets. Each row below uses 130 observed noise backgrounds, 260 injected singles and 520 weak pairs.

| Noise and fit grid | Singles split, earlier rule | Singles split, v0.5.0 | Weak pairs recovered, earlier rule | Weak pairs recovered, v0.5.0 |
| --- | ---: | ---: | ---: | ---: |
| Catalog 2, measured channel times | 108 (41.5%) | **23 (8.8%)** | 98 (18.8%) | **86 (16.5%)** |
| Catalog 2, shared grid | 112 (43.1%) | 25 (9.6%) | 100 (19.2%) | 82 (15.8%) |

On the measured grid, the previous opt-in penalty split 44 singles and recovered 91 weak pairs. Increasing the new weight from 1.5 to 3.0 reduced splits from 23 to 6, but recovery fell from 86 to 68.

A false split is a single pulse fitted with two or more components. Pair recovery requires a distinct fitted arrival within the smaller of two bins and 45% of the separation of each true arrival. All assigned injections count. The Catalog 2 rows use identical data with different timing models.

On measured grids the new default prevented 85 false splits. It lost 14 previously recovered pairs and recovered two the earlier rule missed. In paired resampling by noise background, false splits fell by 32.7 percentage points (95% interval 27.3 to 38.5) and pair recovery fell by 2.3 points (1.0 to 3.8). With one fewer recovery, 85 of 520 would fall below 16.5%. The same injections were used to choose the weight, so the rates describe this calibration sample. A real burst can still contain a weak neighbor that either rule misses.

The earlier rule is available with `--unpenalized-refinement`. It reproduced the v0.2.0 injection endpoint counts in both Catalog 2 timing sets. [Input generation and original timing comparison](data/v0.2.0-timing-injections.zip)

## Channel timing

Measured channel offsets were available for 4,457 of 4,464 observations in the v0.2.0 run. Compared with the v0.1.1 fits on a shared time grid, v0.2.0 had higher whole-window gain in 3,732 of 4,455 fits (83.8%). On-pulse error fell in 3,679 of 4,393 bursts (83.7%), with a median reduction of 0.00849%.

The releases selected the same component count in 3,967 of 4,455 fits. Of the 700 bursts whose scattering decision changed, 581 had a fitted 600 MHz tail shorter than one time bin.
