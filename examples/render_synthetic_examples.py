"""Draw the gallery from a verified run on examples/events or examples/two-pulse.npz."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import AsinhNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from burstsurveyor import verify
from burstsurveyor._storage import read
from burstsurveyor.review import load_reconstruction
from burstsurveyor.science.scintillation import prediction
from make_bursts import CASES, simulate


EXAMPLES = Path(__file__).resolve().parent
FIGURES = EXAMPLES.parent / "docs" / "figures"
INK, TEAL, PURPLE = "#172d46", "#00796b", "#624593"


def two_pulse_stages(run, event, data, observed, fitted):
    """Show the best saved single-pulse trial for the installation example."""
    reference = read(EXAMPLES / "expected.json")
    expected = reference["observed"]
    if (event["source_sha256"] != reference["source_sha256"]
            or any(event[k] != expected[k] for k in ("status", "components", "scatter"))
            or not np.allclose([event["gain"], event["rms_gain"]],
                               [expected["common_gain"], expected["rms_gain"]],
                               rtol=reference["score_relative_tolerance"], atol=0)):
        raise ValueError("This run does not reproduce the bundled two-pulse example")
    primary = read(run / event["primary_receipt"])
    trial = max((t for t in primary["trials"] if t["n"] == 1), key=lambda t: t["gain"])
    # Each trial fits a constant per channel. Use the final baseline as display zero.
    model = prediction(data, trial)
    single = np.full_like(observed, np.nan)
    channels = data.indices
    single[channels] = model + (observed[channels] - model).mean(axis=1, keepdims=True)
    return {"observation": observed, "one-component": single,
            "one-component-residual": observed - single,
            "two-components": fitted, "two-component-residual": observed - fitted}


def draw(path, panels, extent, norm, source_hash):
    """Align each profile with its own dynamic spectrum and use one colour bar."""
    overview = len(panels) > 1
    fig = Figure(figsize=(12, 5.35) if overview else (9, 5))
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(
        2, len(panels) + 1, width_ratios=[1] * len(panels) + [.052 if overview else .025],
        height_ratios=[1, 2.25], hspace=.095, wspace=.265 if overview else .055,
        left=.073 if overview else .103, right=.925 if overview else .895,
        bottom=.123, top=.895 if overview else .955,
    )
    for col, (label, pixels, curve, ylim, color) in enumerate(panels):
        profile = fig.add_subplot(grid[0, col])
        ax = fig.add_subplot(grid[1, col], sharex=profile)
        start, stop, low, high = extent
        t = np.linspace(start, stop, len(curve) + 1)
        profile.axhline(0, color="#acb8c0", lw=.8)
        profile.stairs(curve, t, color=color, lw=1.45, baseline=None)
        profile.fill_between((t[:-1] + t[1:]) / 2, curve, step="mid", color=color, alpha=.08)
        profile.set(ylim=ylim, xlim=(start, stop))
        profile.spines[["top", "right", "bottom"]].set_visible(False)
        profile.spines["left"].set_color("#b4c1c7")
        profile.tick_params(bottom=False, labelbottom=False)
        profile.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
        if label:
            profile.set_title(label, loc="left", weight="bold", color=color, fontsize=13, pad=9)
        mesh = ax.imshow(pixels, origin="lower", aspect="auto", extent=extent,
                         interpolation="nearest", cmap="viridis", norm=norm)
        ax.set(xlabel="Time (ms)", ylim=(low, high))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5 if overview else 9))
        ax.set_yticks([400, 500, 600, 700, 800])
        if col == 0:
            profile.set_ylabel("Mean (a.u.)")
            ax.set_ylabel("Frequency (MHz)")
        else:
            ax.tick_params(labelleft=False)
    bar = fig.colorbar(mesh, cax=fig.add_subplot(grid[1, -1]), label="Intensity (a.u.)")
    if isinstance(norm, AsinhNorm):
        values = [v for v in (-1, 0, 1, 2, 4, 8, 16) if norm.vmin <= v <= norm.vmax]
        bar.set_ticks(values, labels=[str(v) for v in values])
        bar.minorticks_off()
    fig.savefig(path, dpi=160, metadata={"Source": source_hash})
    fig.clear()


def show_blend(path, time, profiles, residual, extent, source_hash):
    """Resolve the two weak precursors on their own time and intensity scales."""
    window = (time >= 17) & (time <= 29)
    t = time[window]
    fig = Figure(figsize=(9, 5))
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(2, 2, width_ratios=(1, .025), height_ratios=(1, 1.3),
                           left=.103, right=.895, bottom=.123, top=.88, hspace=.08, wspace=.055)
    profile = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[1, 0], sharex=profile)
    for key, label, color, style in (("observation", "Observation", INK, "-"),
                                      ("truth", "Injected", PURPLE, ":"),
                                      ("fit", "Fitted model", TEAL, "--")):
        profile.plot(t, profiles[key][window], style, color=color, lw=1.9, label=label)
    profile.set_ylabel("Mean (a.u.)")
    profile.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1))
    profile.spines[["right", "top"]].set_visible(False)
    profile.tick_params(labelbottom=False)
    half = (t[1] - t[0]) / 2
    box = (t[0] - half, t[-1] + half, *extent[2:])
    mesh = ax.imshow(residual[:, window], origin="lower", aspect="auto", extent=box,
                     interpolation="nearest", cmap="viridis")
    ax.set(xlabel="Time (ms)", ylabel="Frequency (MHz)")
    for center, _, _ in CASES["crowded"]["pulses"][:2]:
        profile.axvline(center, ls=":", lw=1, color=INK, alpha=.55)
        ax.axvline(center, ls=":", lw=1, color="white", alpha=.9)
    fig.colorbar(mesh, cax=fig.add_subplot(grid[1, 1]), label="Residual (a.u.)")
    fig.savefig(path, dpi=160, metadata={"Source": source_hash})
    fig.clear()


def limits(values):
    pad = np.ptp(values) * .08
    return np.min(values) - pad, np.max(values) + pad


def render_event(run, event):
    name = Path(event["input_name"]).stem
    simple = name == "two-pulse"
    source = (EXAMPLES if simple else EXAMPLES / "events") / f"{name}.npz"
    with TemporaryDirectory() as tmp:
        data, _, native, fitted, baseline = load_reconstruction(run, event, source, Path(tmp))
        if fitted is None:
            raise ValueError(f"No exported fit for {name}")
        observed = data.e.raw.astype(float) - baseline[:, None]
        if simple:
            stages = two_pulse_stages(run, event, data, observed, fitted)
        else:
            raw, _, truth = simulate(**CASES[name])
            np.testing.assert_allclose(raw, data.e.raw, rtol=1e-6, atol=1e-6)
            stages = {"observation": observed, "truth": truth,
                      "fit": fitted, "residual": observed - fitted}
        channels = data.indices
        profiles = {k: np.average(v[channels], weights=1 / data.var[channels], axis=0)
                    for k, v in stages.items()}
        time = data.t * data.e.coords.dt * 1000
        dt = (time[1] - time[0]) / 2
        freq = data.e.frequency
        df = (freq[1] - freq[0]) / 2
        extent = time[0] - dt, time[-1] + dt, freq[0] - df, freq[-1] + df

    # No clipping or independent colour rescaling. Compress the bright train
    # in the six-pulse case so its three much weaker precursors stay visible.
    low = min(np.nanmin(v) for v in stages.values())
    high = max(np.nanmax(v) for v in stages.values())
    norm = AsinhNorm(2, vmin=low, vmax=high) if name == "crowded" else Normalize(low, high)
    common = limits(np.concatenate(list(profiles.values())))
    folder = FIGURES / f"{name}-views"
    folder.mkdir(parents=True, exist_ok=True)
    overview = []
    for key, pixels in stages.items():
        residual = "residual" in key
        color = PURPLE if residual else INK if key == "observation" else TEAL
        panel = ("", pixels, profiles[key], common, color)
        draw(folder / f"{key}.png", [panel], extent, norm, event["source_sha256"])
        if key in ("observation", "fit", "two-components", "residual", "two-component-residual"):
            label = "Observation" if key == "observation" else f"{event['components']}-component fit"
            if residual:
                label = "Residual"
            # Resolve small departures from zero in the overview's residual profile.
            scale = limits(profiles[key]) if residual else common
            overview.append((label, pixels, profiles[key], scale, color))
    draw(EXAMPLES / f"{name}-fit.png", overview, extent, norm, event["source_sha256"])
    if name == "crowded":
        show_blend(folder / "detail.png", time, profiles, stages["residual"], extent,
                   event["source_sha256"])
    print(name, "Fitted centres at 600 MHz (s)", native["fitburst_parameters"]["arrival_time"])


def render(run):
    events = verify(run)["events"]
    names = {e["input_name"] for e in events}
    if names not in ({"two-pulse.npz"}, {f"{name}.npz" for name in CASES}):
        raise ValueError("Use a run on examples/events or the bundled two-pulse example")
    with rc_context({"font.size": 11, "axes.labelcolor": INK, "axes.edgecolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .75}):
        for event in events:
            render_event(run, event)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="verified example run")
    render(parser.parse_args().run)
