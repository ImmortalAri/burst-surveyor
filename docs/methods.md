# How Burst Surveyor fits a burst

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

These conventions follow [Fonseca et al. (2024), sections 2–3](https://arxiv.org/html/2311.05829), including the option to eliminate spectral amplitudes from the nonlinear fit. Surveyor implements its own integrals, derivatives and search. The optional reference renderer uses [the pinned FitBurst source](../vendor/NOTICE.md) with time oversampling.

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

A smooth spectrum can require multiple terms just to fit two regions of high brightness. Conversely, a timing shift between bands can be real even if the averaged profile has one maximum. [temporal_selection.py](../src/burstsurveyor/science/temporal_selection.py) asks how well fewer temporal shapes predict the data when each shape has its own adjustable spectrum.

1. For each smaller count, refit from a nearest-pair moment merge and from removing the weakest in-window term. Reconsider existing fits at this count. A scattered parent also supplies a zero-tail seed if needed. Apply the same initial ranking rule so a tiny gain does not automatically buy a scattering tail.
2. Partition the $C$ usable channels, in frequency order, into $\min(24,\lfloor\sqrt C\rfloor)$ nearly equal groups. This compromise trades spectral resolution against estimation noise. Within each group, fit one nonnegative fluence per component on alternating channels and predict the complementary channels. Swap halves and sum the gains. Both the forward and simpler model use the same bands. Baselines are eliminated separately in each channel. **Only these local amplitudes are cross-fitted.** Discovery, masks, noise and geometries saw the full data.
3. Let $D$ be the difference between the two cross-fitted, baseline-centred predictions. Under independent Gaussian noise and fixed predictions the standard deviation of the loss difference is $2\sqrt{\sum D_{cj}^2/v_c}$. Inflate this by $\sqrt{\prod_{\rho}(1+\rho)/(1-\rho)}$ using estimated lag-one time and frequency correlations. Choose the first smaller count, in ascending order, with positive held gain and loss within one such scale of the forward fit. This conditional rule gives neither a p-value nor a confidence interval. A model may look competitive when both candidates are poor.
4. At an accepted smaller count, compare the smooth fit with independent nonnegative channel fluences at fixed geometry. If the weighted improvement exceeds $2NC$, refit the geometry for up to four native iterations while solving for channel fluences. This conservative complexity cost counts every channel coefficient, including inactive ones. It is inspired by the Gaussian AIC penalty and is not an exact AIC comparison. The cost controls the **exported spectrum** after count selection. The conditional contrast describes the pre-refit geometry. The refit receives native checks but no second channel comparison. Ordinary forward fits retain their smooth spectra.
5. [Native export](../src/burstsurveyor/science/native.py) checks the replayed score and stored float32 prediction. For smooth spectra it can update fixed-shape strengths if both gains materially improve. A reduction must retain 90% of both forward gains and pass [peak and residual checks](../src/burstsurveyor/science/pulse_coverage.py) on exported pixels. Peak checks skip bands with fewer than eight usable channels. With fewer than twelve in total the replicated-residual check is unavailable. A pass can therefore be uninformative on heavily masked data. If a reduction fails, export tries the original reconstruction and records the rejection. Extra terms kept for this reason are especially weak evidence of separate arrivals.

## Limits on inference

The count is conditional on the proposed shapes, fitting window, bounds and budget. A stalled fit, bound hit or incomplete count search needs review. Noise, sub-bin widths, drift, smearing, intrinsically asymmetric pulses and overlapping tails can trade against DM, scattering and the number of terms. A narrow emitting band may not constrain the extrapolated 600 MHz arrival or fluence. A free spectrum sacrifices spectral slope and curvature estimates.

Surveyor supplies no calibrated FRB parameter errors or posterior probabilities. The optional folded-profile search evaluates a coarse scattering profile at a fixed count with estimated noise. Treat its intervals as conditional diagnostics. Use injection and recovery at the relevant instrumental resolution before inferring a population distribution. See [validation](validation.md) and [input and output conventions](reference.md).
