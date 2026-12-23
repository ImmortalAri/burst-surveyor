"""Check the bundled two-pulse fit and regenerate the walkthrough figures."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from burstsurveyor import verify
from burstsurveyor._storage import read
from burstsurveyor.review import load_reconstruction, plot_verified_event
from burstsurveyor.science.scintillation import prediction


EXAMPLES = Path(__file__).resolve().parent
FIGURES = EXAMPLES.parent / "docs" / "figures" / "two-pulse-views"


def render(run):
    reference = read(EXAMPLES / "expected.json")
    source = EXAMPLES / reference["input"]
    event, = verify(run)["events"]
    expected = reference["observed"]
    if (event["source_sha256"] != reference["source_sha256"]
            or any(event[k] != expected[k] for k in ("status", "components", "scatter"))
            or not np.allclose([event["gain"], event["rms_gain"]],
                               [expected["common_gain"], expected["rms_gain"]],
                               rtol=reference["score_relative_tolerance"], atol=0)):
        raise ValueError("This run does not reproduce the bundled two-pulse example")

    primary = read(run / event["primary_receipt"])
    trial = max((t for t in primary["trials"] if t["n"] == 1), key=lambda t: t["gain"])
    with TemporaryDirectory() as tmp:
        data, _, native, fitted, baseline = load_reconstruction(run, event, source, Path(tmp))
        overview = Path(tmp) / "overview.png"
        plot_verified_event(run, event, source, overview)
        (EXAMPLES / "two-pulse-fit.png").write_bytes(overview.read_bytes())

    # Use a common display zero. Each trial fits its own constant per channel.
    observed = data.e.raw.astype(float) - baseline[:, None]
    single = np.full_like(observed, np.nan)
    channels = data.indices
    model = prediction(data, trial)
    single[channels] = model + (observed[channels] - model).mean(axis=1, keepdims=True)
    stages = {
        "observation": observed,
        "one-component": single,
        "one-component-residual": observed - single,
        "two-components": fitted,
        "two-component-residual": observed - fitted,
    }
    profiles = {
        name: np.average(pixels[channels], weights=1 / data.var[channels], axis=0)
        for name, pixels in stages.items()
    }
    curves = np.concatenate(list(profiles.values()))
    pad = np.ptp(curves) * 0.06
    limit = max(np.nanmax(np.abs(pixels)) for pixels in stages.values())
    time = data.t * data.e.coords.dt * 1000
    dt = (time[1] - time[0]) / 2
    freq = data.e.frequency
    df = (freq[1] - freq[0]) / 2
    extent = time[0] - dt, time[-1] + dt, freq[0] - df, freq[-1] + df
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, pixels in stages.items():
        fig = Figure(figsize=(9, 5), layout="constrained")
        FigureCanvasAgg(fig)
        layout = fig.add_gridspec(2, 2, height_ratios=(1, 2.2), width_ratios=(1, 0.026))
        profile = fig.add_subplot(layout[0, 0])
        profile.plot(time, profiles[name], color="#086370", lw=1.65)
        profile.set(ylabel="Weighted mean", ylim=(curves.min()-pad, curves.max()+pad))
        profile.tick_params(labelbottom=False)
        profile.spines[["top", "right"]].set_visible(False)
        spectrum = fig.add_subplot(layout[1, 0], sharex=profile)
        image = spectrum.imshow(pixels, origin="lower", aspect="auto", extent=extent,
                                interpolation="nearest", cmap="RdBu_r", vmin=-limit, vmax=limit)
        spectrum.set(xlabel="Time from first sample (ms)", ylabel="Frequency (MHz)")
        fig.colorbar(image, cax=fig.add_subplot(layout[1, 1]), label="Intensity (input units)")
        fig.savefig(FIGURES / f"{name}.png", dpi=120, metadata={"Source": event["source_sha256"]})
    print("Gain for one and two components", trial["gain"], event["gain"])
    print("Fitted arrival times at 600 MHz (s)", native["fitburst_parameters"]["arrival_time"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="verified fit of examples/two-pulse.npz")
    render(parser.parse_args().run)
