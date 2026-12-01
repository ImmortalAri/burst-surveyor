"""Render the bundled examples from verified fits and a verified route-rescue result."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.colors import AsinhNorm, Normalize
import numpy as np

from burstsurveyor import __version__, verify
from burstsurveyor.route_rescue import verify_route_rescue
from burstsurveyor.science.fit import load_event
from burstsurveyor.science.model import pulse


EXAMPLES = Path(__file__).resolve().parent
FIGURES = EXAMPLES.parent / "docs" / "figures"
OBSERVED = "#334155"
FIRST_MODEL = "#6c4692"
SELECTED_MODEL = "#087b75"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class PlotData:
    time: np.ndarray
    frequency: np.ndarray
    observed: np.ndarray
    baseline: np.ndarray
    channel_mask: np.ndarray
    weights: np.ndarray
    digest: str

    def profile(self, pixels):
        return np.average(pixels[self.channel_mask], weights=self.weights, axis=0)

    @property
    def extent(self):
        dt = (self.time[1] - self.time[0]) / 2
        df = (self.frequency[1] - self.frequency[0]) / 2
        return self.time[0] - dt, self.time[-1] + dt, self.frequency[0] - df, self.frequency[-1] + df


def load_fit(run, filename, components):
    verify(run)
    event, = load_json(run / "results.json")["events"]
    source = EXAMPLES / filename
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if event["source_sha256"] != digest or event["components"] != components:
        raise ValueError(f"Expected a verified {components}-component fit of {filename}")
    with np.load(source, allow_pickle=False) as raw, np.load(run / event["prediction"], allow_pickle=False) as fit:
        baseline = fit["baseline"]
        mask = fit["channel_mask"]
        weights = 1 / fit["variance"][mask]
        observed = raw["data_full"].astype(float) - baseline[:, None]
        grid = PlotData(fit["time_s"] * 1000, fit["frequency"], observed, baseline, mask, weights, digest)
        return grid, fit["prediction"].astype(float), load_json(run / event["primary_receipt"])


def one_component_model(grid, receipt):
    trial, = (item for item in receipt["trials"] if item["name"] == "brightest_tail")
    with TemporaryDirectory() as scratch:
        data, _ = load_event(EXAMPLES / "two-pulse.npz", scratch)
    channels = np.flatnonzero(grid.channel_mask)
    signal = np.full_like(grid.observed, np.nan)
    signal[channels] = pulse(np.asarray(trial["x"]), trial["n"], trial["scatter"], data.e.coords, channels, data.t)[0]
    # Use the same per-channel intercept as the trial's weighted-loss objective.
    signal[channels] += (grid.observed[channels] - signal[channels]).mean(axis=1, keepdims=True)
    return signal


def load_rescue(run, path, grid):
    verify_route_rescue(run, path)
    result = load_json(path / "result.json")
    if result["disposition"] != "candidate" or result["candidate_components"] != 6:
        raise ValueError("Expected the verified six-component rescue candidate")
    with np.load(path / "prediction.npz", allow_pickle=False) as fit:
        if not np.array_equal(fit["channel_mask"], grid.channel_mask):
            raise ValueError("The default fit and rescue must use the same channels")
        return fit["prediction"].astype(float) + (fit["baseline"] - grid.baseline)[:, None]


def trace(axis, grid, pixels, label, color, *, linestyle="-"):
    axis.plot(grid.time, grid.profile(pixels), color=color, linewidth=1.35, label=label, linestyle=linestyle)


def spectrum(axis, grid, pixels, scale):
    image = axis.imshow(pixels, origin="lower", interpolation="nearest", aspect="auto", extent=grid.extent,
                        cmap="viridis", norm=scale)
    axis.set(xlabel="Time (ms)", ylabel="Frequency (MHz)")
    return image


def colorbar(figure, image, axis):
    bar = figure.colorbar(image, cax=axis, label="Intensity (a.u.)")
    if isinstance(image.norm, AsinhNorm):
        ticks = [-1, 0, 1, 2, 4, 8, 16]
        bar.set_ticks(ticks, labels=[str(value) for value in ticks])
        bar.minorticks_off()


def save(figure, path, grid):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120, facecolor="white", metadata={
        "Description": f"Bundled synthetic observation SHA-256 {grid.digest}. Verified burst surveyor {__version__} fit outputs.",
    })
    plt.close(figure)


def scale_for(grid, models, *, compress_bright=False):
    panels = [grid.observed, *models, *(grid.observed - model for model in models)]
    limit = {"vmin": min(np.nanmin(panel) for panel in panels), "vmax": max(np.nanmax(panel) for panel in panels)}
    return AsinhNorm(linear_width=2, **limit) if compress_bright else Normalize(**limit)


def draw_stages(folder, grid, stages, scale):
    profiles = np.concatenate([grid.profile(pixels) for _, _, pixels, _ in stages])
    padding = np.ptp(profiles) * 0.06
    for name, title, pixels, color in stages:
        figure = plt.figure(figsize=(9, 5), layout="constrained")
        layout = figure.add_gridspec(2, 2, height_ratios=(1, 2.1), width_ratios=(1, 0.024))
        profile = figure.add_subplot(layout[0, 0])
        waterfall = figure.add_subplot(layout[1, 0], sharex=profile)
        profile.set(title=title, ylabel="Weighted intensity", ylim=(profiles.min() - padding, profiles.max() + padding))
        profile.tick_params(labelbottom=False)
        trace(profile, grid, pixels, title, color)
        image = spectrum(waterfall, grid, pixels, scale)
        colorbar(figure, image, figure.add_subplot(layout[1, 1]))
        save(figure, folder / f"{name}.png", grid)


def draw_overview(path, grid, models, labels, scale, *, rescue=False):
    figure = plt.figure(figsize=(12, 7.1 if rescue else 5.5), layout="constrained")
    layout = figure.add_gridspec(3 if rescue else 2, 4, width_ratios=(1, 1, 1, 0.035))
    profile = figure.add_subplot(layout[0, :3])
    profile.set(title="Frequency-averaged pulse profile", xlabel="Time (ms)", ylabel="Weighted intensity",
                xlim=grid.extent[:2])
    trace(profile, grid, grid.observed, "Observed", OBSERVED)
    for model, label, color in zip(models, labels, (FIRST_MODEL, SELECTED_MODEL) if rescue else (SELECTED_MODEL,)):
        trace(profile, grid, model, label, color, linestyle="--")
    profile.legend(loc="upper right", frameon=False)

    if rescue:
        peak_detail = figure.add_subplot(layout[2, 0])
        peak_detail.set(title="Blended peaks (detail)", xlabel="Time (ms)", ylabel="Weighted intensity", xlim=(18, 28.5))
        detail = (grid.time >= 18) & (grid.time <= 28.5)
        local = np.concatenate([grid.profile(panel)[detail] for panel in (grid.observed, *models)])
        padding = np.ptp(local) * 0.09
        peak_detail.set_ylim(local.min() - padding, local.max() + padding)
        for panel, color, style in zip((grid.observed, *models), (OBSERVED, FIRST_MODEL, SELECTED_MODEL), ("-", "--", "--")):
            trace(peak_detail, grid, panel, "", color, linestyle=style)
        for arrival in (21.5, 25.5):
            peak_detail.axvline(arrival, color=OBSERVED, linestyle=":", alpha=0.55, linewidth=0.9)
        panels = [(1, 0, "Observed spectrum", grid.observed),
                  (1, 1, "Default model (5 components)", models[0]),
                  (1, 2, "Rescue model (6 components)", models[1]),
                  (2, 1, "Default residual", grid.observed - models[0]),
                  (2, 2, "Rescue residual", grid.observed - models[1])]
    else:
        panels = [(1, 0, "Observed spectrum", grid.observed), (1, 1, "Selected model", models[0]),
                  (1, 2, "Residual", grid.observed - models[0])]
    for row, col, title, pixels in panels:
        axis = figure.add_subplot(layout[row, col])
        axis.set_title(title)
        image = spectrum(axis, grid, pixels, scale)
    colorbar(figure, image, figure.add_subplot(layout[1:, 3]))
    save(figure, path, grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("two_pulse_run", type=Path, help="fit of examples/two-pulse.npz")
    parser.add_argument("rescue_default_run", type=Path, help="fit of examples/route-rescue-crowded.npz")
    parser.add_argument("rescue_refit_run", type=Path, help="route-rescue result for that same fit")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "normal", "axes.spines.top": False,
                         "axes.spines.right": False})

    two, selected, receipt = load_fit(args.two_pulse_run, "two-pulse.npz", 2)
    first = one_component_model(two, receipt)
    two_scale = scale_for(two, (first, selected))
    draw_stages(FIGURES / "two-pulse-views", two, [
        ("observation", "Synthetic observation", two.observed, OBSERVED),
        ("one-component", "Single scattered component", first, FIRST_MODEL),
        ("one-component-residual", "Residual after one component", two.observed - first, OBSERVED),
        ("two-components", "Selected two-component fit", selected, SELECTED_MODEL),
        ("two-component-residual", "Residual after two components", two.observed - selected, OBSERVED),
    ], two_scale)
    draw_overview(EXAMPLES / "two-pulse-fit.png", two, (selected,), ("Selected fit (2 components)",), two_scale)

    crowded, default, _ = load_fit(args.rescue_default_run, "route-rescue-crowded.npz", 5)
    refit = load_rescue(args.rescue_default_run, args.rescue_refit_run, crowded)
    crowded_scale = scale_for(crowded, (default, refit), compress_bright=True)
    draw_stages(FIGURES / "route-rescue-views", crowded, [
        ("observation", "Synthetic observation", crowded.observed, OBSERVED),
        ("default-model", "Default fit (5 components)", default, FIRST_MODEL),
        ("default-residual", "Residual after the default fit", crowded.observed - default, OBSERVED),
        ("refit-model", "Rescue fit (6 components)", refit, SELECTED_MODEL),
        ("refit-residual", "Residual after the rescue fit", crowded.observed - refit, OBSERVED),
    ], crowded_scale)
    draw_overview(EXAMPLES / "route-rescue-crowded-fit.png", crowded, (default, refit),
                  ("Default fit (5 components)", "Rescue fit (6 components)"), crowded_scale, rescue=True)


if __name__ == "__main__":
    main()
