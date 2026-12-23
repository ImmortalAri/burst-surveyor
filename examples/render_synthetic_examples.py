"""Draw the gallery from a verified run on examples/events or examples/two-pulse.npz."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib import colormaps, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import AsinhNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from burstsurveyor import verify
from burstsurveyor._storage import read
from burstsurveyor.review import load_reconstruction
from burstsurveyor.science.model import pulse
from burstsurveyor.science.native import _internal_components
from burstsurveyor.science.scintillation import prediction
from make_bursts import CASES, simulate


EXAMPLES = Path(__file__).resolve().parent
FIGURES = EXAMPLES.parent / "docs" / "figures"
INK, TEAL, PURPLE, FIT = "#172d46", "#00796b", "#624593", "#d14b09"
TRIALS = {"one-component": 1, "three-component": 3, "four-component": 4}


def saved_trial(run, event, data, observed, count):
    """Place a saved trial on the final fit's channel baselines for comparison."""
    primary = read(run / event["primary_receipt"])
    trial = max((t for t in primary["trials"] if t["n"] == count), key=lambda t: t["gain"])
    # Each trial fits a constant per channel. Use the final baseline as display zero.
    model = prediction(data, trial)
    signal = np.full_like(observed, np.nan)
    channels = data.indices
    signal[channels] = model + (observed[channels] - model).mean(axis=1, keepdims=True)
    return signal


def pulse_profiles(native, data, fitted):
    """Resolve the internal model terms and check their sum against the export."""
    if native["export_backend"] != "internal":
        return None
    row = native["selected"]
    channels = data.indices
    parts = _internal_components(np.asarray(row["x"]), row["n"], row["scatter"],
                                 data.e.coords, channels, data.t, pulse)
    if "channel_amplitudes" in row:
        np.testing.assert_array_equal(row["amplitude_channels"], channels)
        parts *= np.asarray(row["channel_amplitudes"])[:, None, :]
    np.testing.assert_allclose(parts.sum(axis=2), fitted[channels], rtol=1e-6, atol=1e-7)
    return np.average(parts, weights=1 / data.var[channels], axis=0).T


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
    single = saved_trial(run, event, data, observed, 1)
    return {"observation": observed, "one-component": single,
            "one-component-residual": observed - single,
            "fit": fitted, "residual": observed - fitted}


def spectrum(ax, pixels, extent, norm, ticks):
    mesh = ax.imshow(pixels, origin="lower", aspect="auto", extent=extent,
                     interpolation="nearest", cmap="viridis", norm=norm)
    ax.set_xlabel("Time (ms)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=ticks, steps=[1, 2, 2.5, 5, 10]))
    ax.set_yticks([400, 500, 600, 700, 800])
    return mesh


def save(fig, path, source_hash, mesh, bar_position):
    bar = fig.colorbar(mesh, cax=fig.add_subplot(bar_position), label="Intensity (a.u.)")
    if isinstance(mesh.norm, AsinhNorm):
        values = [v for v in (-2, -1, 0, 1, 2, 4, 8, 16, 32)
                  if mesh.norm.vmin <= v <= mesh.norm.vmax]
        bar.set_ticks(values, labels=[str(v) for v in values])
        bar.minorticks_off()
    fig.savefig(path, dpi=160, metadata={"Source": source_hash})
    fig.clear()


def profile_axis(ax, extent, label):
    ax.set(xlim=extent[:2], ylabel=label)
    ax.axhline(0, color="#a7b3be", lw=.8)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#b4c1c7")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
    ax.tick_params(bottom=False, labelbottom=False)


def overlay(ax, time, observed, model, label, trial=None, parts=None):
    """Compare all curves on the same channel weights, baseline and time bins."""
    if parts is not None:
        for curve, color in zip(parts, colormaps["viridis"](np.linspace(.08, .87, len(parts)))):
            ax.fill_between(time, 0, curve, color=color, lw=0, alpha=.24)
            ax.plot(time, curve, color=color, lw=1.05, alpha=.85, zorder=1.5)
    ax.step(time, observed, where="mid", color=INK, lw=1.5, label="Observed")
    if trial is not None:
        ax.plot(time, trial, color=TEAL, lw=1.8, ls=":", label="4-component trial")
    ax.plot(time, model, color=FIT, lw=2, ls=(0, (4, 1.7)), label=label)


def overview(path, time, extent, norm, stages, profiles, count, source_hash, parts):
    """One shared time axis for the comparison and its signed profile residual."""
    fig = Figure(figsize=(12, 7.3))
    FigureCanvasAgg(fig)
    rows = fig.add_gridspec(2, 1, height_ratios=(1, 1.04), hspace=.35,
                            left=.079, right=.92, top=.907, bottom=.087)
    upper = rows[0].subgridspec(2, 1, height_ratios=(3.3, 1), hspace=.09)
    top = fig.add_subplot(upper[0])
    delta = fig.add_subplot(upper[1], sharex=top)
    profile_axis(top, extent, "Mean (a.u.)")
    profile_axis(delta, extent, "Data − fit")
    label = f"{count}-component fit"
    overlay(top, time, profiles["observation"], profiles["fit"], label,
            profiles.get("four-component"), parts)
    top.set_title("Frequency-averaged profile", loc="left", color=INK,
                  weight="bold", fontsize=13, pad=12)
    top.legend(loc="lower right", bbox_to_anchor=(1, 1.023), ncol=3, frameon=False,
               columnspacing=1.35,
               handlelength=3.4, borderaxespad=0)
    delta.step(time, profiles["residual"], where="mid", color=PURPLE, lw=1.12)
    delta.yaxis.set_major_locator(MaxNLocator(nbins=2, symmetric=True, min_n_ticks=2))
    delta.xaxis.set_major_locator(MaxNLocator(nbins=12, steps=[1, 2, 2.5, 5, 10]))
    delta.tick_params(bottom=True, labelbottom=True)
    delta.set_xlabel("Time (ms)")
    lower = rows[1].subgridspec(1, 4, width_ratios=(1, 1, 1, .047), wspace=.14)
    for i, (key, title) in enumerate((("observation", "Observation"), ("fit", label),
                                       ("residual", "Residual"))):
        ax = fig.add_subplot(lower[i])
        mesh = spectrum(ax, stages[key], extent, norm, 5)
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=12.5, pad=8)
        if i == 0:
            ax.set_ylabel("Frequency (MHz)")
        else:
            ax.tick_params(labelleft=False)
    save(fig, path, source_hash, mesh, lower[3])


def stage(path, time, extent, norm, stages, profiles, key, count, source_hash, parts):
    """Keep the data, time axis and scales fixed while stepping through saved trials."""
    walkthrough = "four-component" in stages
    fig = Figure(figsize=(10, 4.25) if walkthrough else (9, 5))
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(2, 2, width_ratios=(1, .025),
                            height_ratios=(1, 1.34 if walkthrough else 2.2),
                            left=.103, right=.895, top=.89 if walkthrough else .903,
                            bottom=.145 if walkthrough else .123,
                            hspace=.095, wspace=.055)
    top = fig.add_subplot(grid[0, 0])
    profile_axis(top, extent, "Mean (a.u.)")
    if "residual" in key:
        top.step(time, profiles[key], where="mid", color=PURPLE, lw=1.25, label="Data − fit")
    elif key == "truth":
        top.plot(time, profiles[key], color=PURPLE, lw=1.6, label="Injected")
        top.plot(time, profiles["fit"], color=FIT, lw=2, ls="--", label="Fitted")
    elif walkthrough and key == "observation":
        top.step(time, profiles[key], where="mid", color=INK, lw=1.5, label="Observed")
    elif key in TRIALS:
        overlay(top, time, profiles["observation"], profiles[key], f"{TRIALS[key]}-component trial")
    else:
        overlay(top, time, profiles["observation"], profiles["fit"], f"{count}-component fit",
                parts=parts if key == "fit" and not walkthrough else None)
    top.set_ylim(limits(np.concatenate(list(profiles.values()))))
    top.legend(frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(.5, 1),
               borderaxespad=0, handlelength=3.1)
    ax = fig.add_subplot(grid[1, 0], sharex=top)
    ax.set_ylabel("Frequency (MHz)")
    mesh = spectrum(ax, stages[key], extent, norm, 9)
    save(fig, path, source_hash, mesh, grid[1, 1])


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
    profile.plot(t, profiles["truth"][window], ":", color=PURPLE, lw=1.9, label="Injected")
    overlay(profile, t, profiles["observation"][window], profiles["fit"][window],
            "5-component fit")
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


def shoulder(data, time, stages, event):
    """Average just the band around the 704 MHz shoulder, using the fitted baselines."""
    freq = data.e.frequency
    band = (freq >= 650) & (freq < 750)
    use = data.indices[band[data.indices]]
    window = (time >= 11) & (time <= 25)
    curves = [np.average(stages[k][use], weights=1 / data.var[use], axis=0)[window]
              for k in ("observation", "fit")]
    return dict(time=time[window], curves=curves, count=event["components"],
                residual=stages["residual"][band][:, window], source=event["source_sha256"])


def compare_shoulders(path, pair):
    """Show the two separate fits on identical axes and a common residual scale."""
    fig = Figure(figsize=(9, 5))
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, .045), height_ratios=(1, 1.15),
                            left=.102, right=.904, bottom=.123, top=.81, hspace=.12, wspace=.15)
    panels = [pair["knife-edge"], pair["knife-edge-faint"]]
    norm = Normalize(np.min([p["residual"] for p in panels]),
                     np.max([p["residual"] for p in panels]))
    ylim = limits(np.array([p["curves"] for p in panels]))
    for i, panel in enumerate(panels):
        time = panel["time"]
        half = (time[1] - time[0]) / 2
        extent = time[0] - half, time[-1] + half, 650, 750
        profile = fig.add_subplot(grid[0, i])
        ax = fig.add_subplot(grid[1, i], sharex=profile)
        profile_axis(profile, extent, "Mean (a.u.)" if i == 0 else "")
        profile.set_ylim(ylim)
        overlay(profile, time, *panel["curves"], "Selected fit")
        title = "Original shoulder" if i == 0 else "1.6% fainter"
        profile.set_title(f"{title}  ·  {panel['count']} components", fontsize=11.5,
                          color=INK, weight="bold", pad=8)
        mesh = ax.imshow(panel["residual"], origin="lower", aspect="auto", extent=extent,
                         interpolation="nearest", cmap="viridis", norm=norm)
        ax.set(xlabel="Time (ms)", yticks=[650, 675, 700, 725, 750])
        if i == 0:
            ax.set_ylabel("Frequency (MHz)")
            fig.legend(*profile.get_legend_handles_labels(), loc="upper center", ncol=2,
                       frameon=False, handlelength=3.1, bbox_to_anchor=(.5, .997))
        else:
            profile.tick_params(labelleft=False)
            ax.tick_params(labelleft=False)
    fig.colorbar(mesh, cax=fig.add_subplot(grid[1, 2]), label="Residual (a.u.)")
    sources = ", ".join(p["source"] for p in panels)
    fig.savefig(path, dpi=160, metadata={"Source": sources})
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
            if name == "knife-edge":
                for key in ("three-component", "four-component"):
                    stages[key] = saved_trial(run, event, data, observed, TRIALS[key])
        channels = data.indices
        profiles = {k: np.average(v[channels], weights=1 / data.var[channels], axis=0)
                    for k, v in stages.items()}
        parts = pulse_profiles(native, data, fitted)
        time = data.t * data.e.coords.dt * 1000
        dt = (time[1] - time[0]) / 2
        freq = data.e.frequency
        df = (freq[1] - freq[0]) / 2
        extent = time[0] - dt, time[-1] + dt, freq[0] - df, freq[-1] + df
        detail = shoulder(data, time, stages, event) if name.startswith("knife-edge") else None

    # No clipping or independent colour rescaling. Compress the bright train
    # in the six-pulse case so its three much weaker precursors stay visible.
    low = min(np.nanmin(v) for v in stages.values())
    high = max(np.nanmax(v) for v in stages.values())
    norm = AsinhNorm(2, vmin=low, vmax=high) if name == "crowded" else Normalize(low, high)
    count, source_hash = event["components"], event["source_sha256"]
    overview(EXAMPLES / f"{name}-fit.png", time, extent, norm, stages, profiles,
             count, source_hash, parts)
    print(name, "Fitted centres at 600 MHz (s)", native["fitburst_parameters"]["arrival_time"])
    if name == "knife-edge-faint":
        return detail

    folder = FIGURES / f"{name}-views"
    folder.mkdir(parents=True, exist_ok=True)
    legacy = {"fit": "two-components", "residual": "two-component-residual"} if simple else {}
    for key in stages:
        stage(folder / f"{legacy.get(key, key)}.png", time, extent, norm, stages,
              profiles, key, count, source_hash, parts)
    if name == "crowded":
        show_blend(folder / "detail.png", time, profiles, stages["residual"], extent,
                   source_hash)
    return detail


def render(run):
    events = verify(run)["events"]
    names = {e["input_name"] for e in events}
    if names not in ({"two-pulse.npz"}, {f"{name}.npz" for name in CASES}):
        raise ValueError("Use a run on examples/events or the bundled two-pulse example")
    with rc_context({"font.size": 11, "axes.labelcolor": INK, "axes.edgecolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .75}):
        details = {Path(e["input_name"]).stem: render_event(run, e) for e in events}
        if "knife-edge" in details:
            compare_shoulders(FIGURES / "knife-edge-views" / "detail.png", details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="verified example run")
    render(parser.parse_args().run)
