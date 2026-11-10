# Burst Surveyor

Burst Surveyor fits dedispersed radio bursts with FitBurst. Give a coding agent this package and a folder of NPZ files, and ask it to follow [AGENTS.md](AGENTS.md). It will run the fits, inspect the residuals and handle follow-up fits where needed, then return `report.csv`, `report.json` and the figures for review.

The main check is to look at the fitted pulse profile and residuals, first with the coding agent and then yourself. Each decision in `decisions.json` includes `source_sha256` and `packet_sha256`, which link it to the exact input, fit and figure that were inspected.

The reported `gain` measures how much the fit reduces the weighted squared error compared with a constant baseline in each channel. `rms_gain` uses alternate RMS weights. Both are measured on the fitted data, so a higher gain alone does not justify adding another component.

**Seven synthetic pulses.** The initial fit missed the pulse at 135 ms. The residual check prompted a follow-up fit that recovered it and passed the numerical acceptance checks. The [NPZ file](examples/seven-pulse.npz) is included.

![Seven-pulse reconstruction and residuals](examples/seven-pulse.png)

**Two synthetic pulses.** Both pulses were recovered in the initial fit, so no follow-up was needed. The [NPZ file](examples/two-pulse.npz) is included.

![Two-pulse reconstruction and residuals](examples/two-pulse.png)
