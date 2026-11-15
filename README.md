# burst surveyor

burst surveyor fits dedispersed radio bursts and folded pulsar profiles with FitBurst. Give your coding agent this repository and your observations, and ask it to follow [AGENTS.md](AGENTS.md).

The examples below show the observed pulse profile and spectrum alongside the fitted reconstruction and residuals. 

### Seven pulses

A synthetic example after a follow-up fit recovered a missed pulse.

![Seven synthetic pulses after a follow-up fit, showing the pulse profile, observed spectrum, reconstruction and residuals](examples/seven-pulse.png)

The agent inspects each fit and returns figures and verified reports, leaving persistent or ambiguous problems marked for review so that you can focus on the events that need attention. Model components can overlap in time and frequency, so they should not automatically be interpreted as separate physical pulses.

Observations and generated reports stay local, and the [guide](docs/guide.md) explains the [input format](docs/reference.md), installation and fitting workflow in more detail.

