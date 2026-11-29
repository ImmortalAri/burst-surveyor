# Validation of the default burst fit

## Reconstruction

burst surveyor v0.2.0 and v0.1.1 reconstructed the same 4,455 of 4,464 CHIME/FRB Catalog 2 intensity observations. For 4,445 bursts, we scored both fits and the saved catalog model on identical observed pixels. [Catalog data](https://chime-frb.ca/catalogs/catalog2)

| Fitter | ≥90% of catalog whole-window gain | Higher whole-window gain | Lower on-pulse error | Median on-pulse error reduction |
| --- | ---: | ---: | ---: | ---: |
| v0.2.0 | **4,426/4,441 (99.7%)** | 4,283/4,445 (96.4%) | 4,079/4,386 (93.0%) | 0.0115% |
| v0.1.1 | 3,856/4,441 (86.8%) | 2,753/4,445 (61.9%) | 2,404/4,386 (54.8%) | 0.00137% |

Whole-window gain is the fraction of noise-weighted squared error removed relative to a constant intensity per channel. The 90% threshold applies only to positive catalog gains. On-pulse error uses the same weights within the saved v0.1.1 on-pulse mask. The median includes all 4,386 bursts with on-pulse bins.

## Component counts

Whole-window gains agreed within 0.1 percentage point for 4,350 of 4,445 v0.2.0 fits (97.9%). Of those fits, 3,093 (71.1%) used a different component count from the catalog.

### Penalized refinement on known-pulse injections

| Noise data | Fit time grid | Singles split, default | Singles split, penalized | Pairs recovered, default | Pairs recovered, penalized |
| --- | --- | ---: | ---: | ---: | ---: |
| Catalog 2 intensity | Measured per channel | 108/260 (41.5%) | 44/260 (16.9%) | 98/520 (18.8%) | 91/520 (17.5%) |
| Catalog 2 intensity | Shared | 112/260 (43.1%) | 45/260 (17.3%) | 100/520 (19.2%) | 93/520 (17.9%) |

A split is any single pulse fitted with two or more components. A recovered pair has a distinct fitted arrival within the smaller of two bins and 45% of the separation for each injected arrival. All assigned cases enter the rates. The measured-grid penalized fit missed both targets, at most 15% false splits and at least 18% pair recovery. The default retains higher sensitivity on this sample. The catalog false-split rate cannot be inferred from the injected mixture.

On the 65 measured-grid backgrounds outside calibration, the penalized fit split 28/130 singles and recovered 49/260 weak pairs. Across all 130 measured-grid backgrounds, 104 of the 108 original false splits first appeared during spectral refinement. The paired change in false splits was -24.6 percentage points (95% background-bootstrap interval -30.0 to -19.2). The change in pair recovery was -1.3 points (-3.1 to 0.2).

The default source at `da37a4d` reproduced the v0.2.0 endpoint counts in both Catalog 2 timing sets. In the original timing comparison, measured offsets reduced on-pulse squared error in 720 of 770 paired exports (median reduction 0.0526%). [Timing protocol, input generation and original results](data/v0.2.0-timing-injections.zip)

## Channel timing

Measured channel offsets were available for 4,457 of 4,464 observations in the v0.2.0 run. Compared with the v0.1.1 fits on a shared time grid, v0.2.0 had higher whole-window gain in 3,732 of 4,455 fits (83.8%). On-pulse error fell in 3,679 of 4,393 bursts (83.7%), with a median reduction of 0.00849%.

The releases selected the same component count in 3,967 of 4,455 fits. Of the 700 bursts whose scattering decision changed, 581 had a fitted 600 MHz tail shorter than one time bin.
