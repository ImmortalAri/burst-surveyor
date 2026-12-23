# How burst surveyor fits a burst

The default `bounded` search estimates a provisional reconstruction from a dedispersed intensity array. A temporal component has one Gaussian centre and width at all frequencies before propagation. A spectral feature need not imply a second arrival.

## Physical and empirical model

Let $c$ label frequency channels, $j$ time bins and $i$ components. With $\nu$ in MHz, reference $\nu_0=600$ MHz and $u=\ln(\nu/\nu_0)$, the smooth fluence and pulse centre are

$$F_i(\nu)=F_{i0}\exp(\gamma_i u+r_i u^2),$$

$$\mu_i(\nu)=t_i+K\,\Delta{\rm DM}\,(\nu^{-2}-\nu_0^{-2}),\quad
K=1/(2.41\times10^{-4}).$$

The dispersion delay is in seconds for residual DM in pc cm$^{-3}$. The cold-plasma law describes dispersion. The Gaussian shape and running power law are empirical. All components share the residual DM and, in the scattered model, $\tau(\nu)=\tau_0(\nu/\nu_0)^{-4}$. The tail is a normalized causal exponential. The zero-tail model is fitted separately.

With time bin width $\Delta t$ and centre $s_{cj}=j\Delta t+\delta_c$, the predicted bin average is

$$m_{cj}=b_c+\sum_i\frac{F_i(\nu_c)}{\Delta t}
\left[H_i(s_{cj}+\Delta t/2-\mu_i)-H_i(s_{cj}-\Delta t/2-\mu_i)\right].$$

For $z=v/\sigma_i$, $H_i(v)=\Phi(z)$ without scattering. With $q=\sigma_i/\tau$, the Gaussian–exponential convolution gives

$$H_i(v)=\Phi(z)-\exp(q^2/2-qz)\Phi(z-q).$$

[model.py](../src/burstsurveyor/science/model.py) evaluates the second term with a scaled complementary error function when $q\ge z$. Contiguous bins share edge evaluations. Derivatives use the same edges, with a short-tail expansion for the cancellation-prone log-timescale derivative. Tests compare the CDF and its derivatives against independent quadrature.

These conventions follow [Fonseca et al. (2024), sections 2–3](https://arxiv.org/html/2311.05829), including the option to eliminate spectral amplitudes from the nonlinear fit. burst surveyor implements its own integrals, derivatives and search. The optional reference renderer uses [the pinned FitBurst source](../vendor/NOTICE.md) with time oversampling.

**Frequency integration is absent.** Both renderers use channel centres. For a narrow top-hat channel of width $|\Delta\nu|$, the approximate sweep within it is $2K\,|{\rm DM}_{\rm uncorr}|\,|\Delta\nu|/\nu^3$. The uncorrected intra-channel DM depends on how the original voltages were processed. The residual DM between channel centres generally cannot supply it. Check the instrument response before interpreting a fitted width or tail. See [Fonseca et al., section 2.4](https://arxiv.org/html/2311.05829#S2.SS4) and the [CHIME/FRB morphology analysis](https://doi.org/10.3847/1538-4357/ac33ac).

## Objective and computation

1. Exclude constant or nonfinite channels. Estimate off-burst bins from a smoothed, median-subtracted profile. A conservative screen can also exclude channels adjacent to gaps when both drift and correlation are large. See [channel_mask.py](../src/burstsurveyor/science/channel_mask.py) for the criteria and rejection cap.
2. Shrink each off-burst sample variance toward the median positive variance with data weight $N_{\rm off}/(N_{\rm off}+20)$. If fewer than 16 off-burst bins remain, use the lowest part of the smoothed profile and flag the estimate. The alternate weighting uses the all-bin variance including the signal. It checks sensitivity to weighting and is not an independent noise estimate.
3. Minimize $\sum_{cj}(y_{cj}-m_{cj})^2/v_c$. At fixed signal $p$, eliminate $b_c$ exactly as the channel mean of $y-p$. Gain $G$ is the decrease in this objective from baseline alone. This is a Gaussian working model with plug-in variances. With correlated pixels, interference or a contaminated off-burst window, interpreting the loss as a calibrated chi-square is unsafe.
4. [engine.py](../src/burstsurveyor/science/engine.py) uses log widths and fluences, component-specific frequency pivots and a DM coordinate in full-band delay bins. It scales the Gauss–Newton equations by the Jacobian column norms, damps the step, projects to bounds and accepts a step only on a lower loss. At fixed geometry and spectral shape the amplitude problem is linear. [amplitudes.py](../src/burstsurveyor/science/amplitudes.py) accumulates a small Gram matrix, removes numerically singular directions and solves nonnegative least squares at initialization and after movement.
5. At most 24 frequency groups keep the early fits small. Each uses a representative frequency and, when supplied, four weighted sampling-offset quantiles. Native refinement and scoring use the original channels and their offsets. Tiled Jacobians, reusable edge values and one numerical thread per worker limit computation and memory. Grouping can miss structure within a group.

## Candidate search

The following are empirical search choices. They do not define a likelihood-ratio test.

- [Discovery](../src/burstsurveyor/science/fit.py) clips standardized pixels only while forming full-, half- and quarter-band profiles. Gaussian smoothing over powers of two nominates up to three time regions. A rectangular search over frequency and time can supply a seed or one residual addition.
- Joint fits compare unscattered and scattered models. The first score is $G-4(5N+s)$, with $N$ components and scattering flag $s$. Within $\max(4,0.015\max(0,G_{\rm best}))$ of the top score the simpler model wins. Residual DM is common to all trials.
- [Sub-band refinement](../src/burstsurveyor/science/spectral_split.py) looks for band-specific residuals or changes in peak timing and width unexplained by the current model. It can split one term into two or propose one addition. A distinct full-band peak is unnecessary. At most two promoted geometries get native refinement.
- [Refinement scoring](../src/burstsurveyor/science/refinement.py) compares successively more complex candidates against the current choice. Under both weights an added $\Delta k$ parameters must gain more than $m\max(1.5h\Delta k,0.001\max(G,0))$. The noise factor $h$ uses off-burst grouped variance and estimated correlation. The inherited multiplier $m$ doubles for a close addition, otherwise it is one. This screen controls the candidate pool. It cannot distinguish a better spectral reconstruction from another arrival. The default search can propose at most five terms in its current sequence.

## Comparing arrival counts

A smooth spectrum may need several terms to mimic two bright bands. Conversely, a timing shift between bands can be real even if the averaged profile has one maximum. [Temporal selection](../src/burstsurveyor/science/temporal_selection.py) asks whether fewer temporal shapes suffice when each shape can vary in brightness across the band.

### Candidate geometry

For each smaller count $n$, warm starts come from merging the nearest pair in units of width, dropping the weakest in-window term, and the best existing fit of each scattering type at that count. Each scattered merge or deletion also supplies a zero-tail seed matched in mean and variance at 600 MHz. Duplicate seeds are removed. Up to eight grouped Gauss–Newton iterations refine times, widths, DM and any tail with nonnegative fluences per group. This uses the same coarse grid as discovery. No candidate wins solely because its smooth spectrum fits a bright patch.

### Comparing predictions

1. Split the $C$ usable channels in frequency order into $B=\min(24,\lfloor\sqrt C\rfloor)$ nearly equal bands. For each candidate and the forward fit, solve for one nonnegative amplitude per shape per band on half the channels. Predict the other half and swap. Sum both gains. Eliminate channel offsets in intensity on each channel separately. At each count, retain the highest held gain separately for the zero-tail and scattered shapes.
2. Usually the halves alternate by channel. Estimate the mean lag-one off-burst correlation $\rho_c$ of adjacent native channels, skipping gaps. With $P$ adjacent usable pairs and $T$ off-burst samples, use blocks of roughly four channels when $\rho_c\sqrt{PT}>2$ and the band has at least eight channels. The two folds differ in size by at most one. Short blocks at both ends limit imbalance from spectral slopes. Peak coverage and residual checks use the same layout rule on their own channel subsets. This empirical switch reduces leakage from adjacent noise while retaining interleaving for fine structure in uncorrelated data. It cannot remove common-mode interference.
3. Compare the best shapes at each count to the forward fit, in ascending count order. Let $D$ be the difference of the baseline-centred predictions. For **fixed** predictions and independent Gaussian noise the standard deviation of the loss difference is $2\sqrt{\sum D_{cj}^2/v_c}$. Multiply it by $\sqrt{\prod_{\rho}(1+\rho)/(1-\rho)}$ using off-burst lag-one time correlation and the larger of grouped and native frequency correlations. The candidate needs positive held gain and a loss within one such scale of the forward fit. Where both shapes are available, test the scattered fit first only if its gain over the zero-tail fit exceeds both four units and the paired loss scale between those two predictions. Otherwise test only the zero-tail fit. If the preferred scattered fit fails the count or reconstruction checks, try the zero-tail fit at the same count before moving on.

Only local amplitudes are cross-fitted. Discovery, masks, noise and geometry saw the whole observation. The two folds share fitted quantities. The loss scale is a comparison rule, not a calibrated standard error. In a simplified white-noise calculation with one unconstrained, orthogonal extra amplitude per band and equal fold information, the extra term pays about $2B$ in expected predictive gain. At zero signal the fold noise terms contribute $4Z_0Z_1-Z_0^2-Z_1^2$ per band for independent standard normals. Their variance is 20, while the mean squared fixed-prediction scale is 8. Nonnegativity, correlated channels and fitted geometry change these numbers. Weak shoulders can be lost even at substantial total signal-to-noise, especially when the first pulse can absorb most of the second.

### Spectrum and native checks

At a competitive count, compare the native gain of a grouped smooth refit to two alternatives at the screened geometry. One fits amplitudes jointly on the same $B$ bands and the other fits each channel separately. Rank by gain minus twice the number of spectral coefficients, respectively $3n$, $nB$ or $nC$. This AIC-inspired working cost counts inactive coefficients. The geometries and constraints make this an approximate ranking. Pooled and independent solutions both export ordinary channel amplitudes. The pooled values repeat within bands.

Polish the winning spectrum on native samples for up to three iterations for smooth fits or eight for profiled spectra. Recheck the conditional count comparison at this geometry. When neither eligible shape at this count passes both that comparison and the reconstruction checks, proceed to the next larger count. A work limit leaves the original fit in place with an incomplete comparison.

[Reconstruction checks](../src/burstsurveyor/science/native.py) run during selection and again on exported float32 pixels. For both primary and alternate weights, require positive gain and limit the loss relative to the forward fit with $N$ terms to

$$G_N-G_n\leq\max\{0.10G_N,\;4\cdot5(N-n)h\}.$$

The second allowance uses the forward cost of five smooth parameters per removed pulse and the corresponding [noise unit](../src/burstsurveyor/science/refinement.py). It avoids an excessively small allowance on faint events. It does not protect a weak neighbor of a bright pulse by itself. [Peak and residual checks](../src/burstsurveyor/science/pulse_coverage.py) test for missed replicated features. Peak coverage inflates its theoretical noise floor using the larger native or grouped frequency correlation. Bands with fewer than eight usable channels skip the peak check. The residual comparison requires twelve channels overall. A pass can therefore be uninformative on heavily masked data.

The final exporter can update fixed-shape smooth strengths if both gains materially improve. A last failure on the rendered artifact restores the original reconstruction and records the rejection. Extra terms retained to preserve a reconstruction are especially weak evidence of distinct physical arrivals.

## Limits on inference

The count is conditional on the proposed shapes, fitting window, bounds and budget. A stalled fit, bound hit or incomplete count search needs review. Noise, sub-bin widths, drift, smearing, intrinsically asymmetric pulses and overlapping tails can trade against DM, scattering and the number of terms. A narrow emitting band may not constrain the extrapolated 600 MHz arrival or fluence. A free spectrum sacrifices spectral slope and curvature estimates.

burst surveyor supplies no calibrated FRB parameter errors or posterior probabilities. The optional folded-profile search evaluates a coarse scattering profile at a fixed count with estimated noise. Treat its intervals as conditional diagnostics. Use injection and recovery at the relevant instrumental resolution before inferring a population distribution. See [validation](validation.md) and [input and output conventions](reference.md).
