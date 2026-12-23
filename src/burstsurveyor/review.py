"""Build a review queue or render an observed spectrum, model and residual."""

from pathlib import Path
import tempfile
import time

from ._storage import read, sha256


def find_event(summary, event_id):
    for event in summary["events"]:
        if event["id"] == event_id:
            return event
    raise ValueError(f"Unknown event ID {event_id!r}. See results.json.")


def fit_checks(event, native, primary):
    """Check the actual export. A preliminary reduction can fail native checks."""
    flags = []
    if event["status"] != "provisional":
        flags.append(event["status"])
    peak = event.get("residual_peak")
    if peak is not None and peak >= 6:
        flags.append("residual_peak")
    chosen = native.get("analytic_incumbent") or native.get("selected") or {}
    termination = chosen.get("termination")
    if termination in {"wall_limit", "work_limit", "iteration_limit"}:
        flags.append("budget_limited")
    if termination == "stalled":
        flags.append("stalled")
    if chosen.get("active_bounds"):
        flags.append("parameter_boundary")
    temporal = (primary.get("bounded_review") or {}).get("temporal_selection", {})
    if native.get("rejected_reduction") or any(
        trial.get("reason") == "native_guard" for trial in temporal.get("trials", ())
    ):
        flags.append("reconstruction_requires_extra_terms")
    if temporal.get("status") == "incomplete":
        flags.append("incomplete_count_search")
    return dict(flags=flags, termination=termination)


def queue(run, *, sample_clean=0):
    """Report reasons to inspect a result. Flags indicate questions, not probabilities."""
    from .batch import verify

    run = Path(run)
    summary = verify(run)
    if type(sample_clean) is not int or sample_clean < 0:
        raise ValueError("The unflagged sample size must be a nonnegative integer")
    rows, controls = [], []
    for event in summary["events"]:
        native = read(run / event["native_receipt"])
        checks = fit_checks(event, native, read(run / event["primary_receipt"]))
        item = dict(
            id=event["id"],
            input_name=event["input_name"],
            source_sha256=event["source_sha256"],
            **checks,
            residual_peak=event.get("residual_peak"),
            status=event["status"],
            reasons=event.get("reasons", []),
        )
        if checks["flags"]:
            rows.append(item)
        elif sample_clean:
            controls.append(dict(item, flags=["audit_sample"]))
    return (
        sorted(
            rows,
            key=lambda r: (
                r["status"] != "unresolved",
                -(r["residual_peak"] if r["residual_peak"] is not None else -1),
                r["id"],
            ),
        )
        + sorted(controls, key=lambda r: (r["source_sha256"], r["id"]))[:sample_clean]
    )


def load_for_review(path, scratch, source_hash, *, mode="bounded"):
    from ._dispatch import MEMORY_WAIT_SECONDS, MIB, estimate_bytes, memory_budget
    from .science import inspect_npz, load_event

    needed = estimate_bytes(inspect_npz(path))
    deadline = time.monotonic() + MEMORY_WAIT_SECONDS
    while memory_budget() < needed:
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Review needs {needed / MIB:.0f} MiB of available memory beyond the system reserve"
            )
        time.sleep(1)
    data, entry = load_event(path, scratch, mode=mode)
    if entry["source_sha256"] != source_hash:
        raise ValueError("The raw NPZ differs from the sealed event")
    return data, entry


def load_reconstruction(run, event, source, scratch):
    """Pair a verified event with the exact native data and saved prediction."""
    import numpy as np

    if event["status"] not in {"provisional", "unresolved"}:
        raise ValueError(f"Event has no usable reconstruction ({event['status']})")
    mode = read(run / "manifest.json")["method"]["policy"]["mode"]
    data, entry = load_for_review(source, scratch, event["source_sha256"], mode=mode)
    native = read(run / event["native_receipt"])
    if not event.get("prediction"):
        return data, entry, native, None, data.base
    path = run / event["prediction"]
    if sha256(path) != native["prediction_sha256"]:
        raise ValueError("Changed native prediction")
    with np.load(path, allow_pickle=False) as archive:
        check_review_grid(data, entry, archive)
        return data, entry, native, archive["prediction"], archive["baseline"]


def _display_data(data, entry, signal, baseline):
    """Pool pixels for display only; compute the profile on unpooled usable channels."""
    import numpy as np

    nf, nt = data.e.raw.shape
    fs, ts = max(1, (nf + 179) // 180), max(1, (nt + 449) // 450)
    starts = np.arange(0, nt, ts)
    widths = np.minimum(ts, nt - starts)
    ncurves = 1 if signal is None else 2
    images = np.zeros((ncurves, (nf + fs - 1) // fs, len(starts)))
    profile = np.zeros((ncurves, len(starts)))
    counts = np.zeros(images.shape[1], dtype=int)
    weight_sum = 0.0
    for i in data.indices:
        obs = data.e.raw[i].astype(float) - baseline[i]
        curves = np.array([obs] if signal is None else [obs, signal[i]])
        pooled = np.add.reduceat(curves, starts, axis=1) / widths
        weight = 1.0 / data.var[i]
        profile += weight * pooled
        weight_sum += weight
        images[:, i // fs] += pooled * np.sqrt(weight)
        counts[i // fs] += 1
    profile /= weight_sum
    images /= np.where(counts, counts, np.nan)[None, :, None]
    grid = entry["grid"]
    time = (np.r_[starts, nt] - 0.5) * grid["res_time"] * 1000
    freq = grid["freqs_bin0"] + np.r_[np.arange(0, nf, fs), nf] * grid["res_freq"]
    return dict(
        images=images, profile=profile, time=time, freq=freq, time_step=ts, freq_step=fs
    )


def _render(view, event, destination):
    import os
    import numpy as np
    from matplotlib import colormaps, rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    images = list(view["images"])
    modeled = len(images) == 2
    if modeled:
        images.append(images[0] - images[1])
    finite = np.abs(images[0][np.isfinite(images[0])])
    limit = max(float(np.percentile(finite, 99.7)), 1e-12)
    mids = (view["time"][:-1] + view["time"][1:]) * 0.5
    labels = ("Observed", "Fitted reconstruction", "Residual")
    with rc_context(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    ):
        fig = Figure(
            figsize=(11.6, 5.6) if modeled else (7.0, 5.2), layout="constrained"
        )
        FigureCanvasAgg(fig)
        grid = fig.add_gridspec(
            2,
            len(images) + 1,
            height_ratios=[1.0, 1.65],
            width_ratios=[1.0] * len(images) + [0.035],
        )
        top = fig.add_subplot(grid[0, :-1])
        top.plot(
            mids,
            view["profile"][0],
            color="#26323b",
            linewidth=1.2,
            drawstyle="steps-mid",
            label="Observed",
        )
        if modeled:
            top.plot(
                mids,
                view["profile"][1],
                color="#bb4d29",
                linewidth=1.9,
                label="Fitted model",
            )
        top.set(
            xlim=view["time"][[0, -1]],
            xlabel="Time from first sample (ms)",
            ylabel="Intensity (input units)",
        )
        top.set_title(
            "Pulse profile   ·   inverse-variance channel mean", loc="left", fontsize=11
        )
        top.legend(loc="upper right", frameon=False, ncol=2)
        color = colormaps["viridis"].with_extremes(bad="#e3e5e7")
        first = None
        for j, panel in enumerate(images):
            ax = fig.add_subplot(grid[1, j], sharey=first)
            mesh = ax.pcolormesh(
                view["time"],
                view["freq"],
                panel,
                cmap=color,
                vmin=-limit,
                vmax=limit,
                shading="flat",
                rasterized=True,
            )
            ax.set(xlabel="Time (ms)", ylim=(min(view["freq"]), max(view["freq"])))
            ax.set_title(labels[j], loc="left", fontsize=11)
            if first is None:
                first = ax
                ax.set_ylabel("Frequency (MHz)")
            else:
                ax.tick_params(axis="y", labelleft=False)
        fig.colorbar(
            mesh, cax=fig.add_subplot(grid[1, -1]), label="Signal / channel noise"
        )
        suffix = "" if modeled else "  ·  no supported model"
        fig.suptitle(event["input_name"] + suffix, fontsize=13)
        # Exclusive atomic publication keeps interrupted or competing writers out.
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            rendered = Path(temp) / "figure.png"
            fig.savefig(rendered, format="png", dpi=145)
            if os.name == "nt":
                os.rename(rendered, destination)
            else:
                os.link(rendered, destination)
    return limit


def check_review_grid(data, entry, archive):
    """Never apply new masks or weights silently to an older sealed prediction."""
    import numpy as np

    offsets = getattr(data.e.coords, "channel_time_offset_bins", None)
    if ((offsets is not None) != ("channel_time_offset_s" in archive)
            or (offsets is not None and not np.array_equal(
                archive["channel_time_offset_s"], offsets * data.e.coords.dt
            ))
            or str(archive["source_sha256"]) != entry["source_sha256"]
            or not np.array_equal(archive["channels"], data.indices)
            or not np.array_equal(archive["offburst_time_mask"], data.noise_time)
            or not np.array_equal(archive["frequency"], data.e.frequency)
            or not np.array_equal(archive["time_s"], data.t * data.e.coords.dt)
            or any(not np.array_equal(archive[key][data.indices], values[data.indices])
                   for key, values in (("variance", data.var), ("rms_variance", data.rms_var)))):
        raise ValueError("Published model and original grid, mask or noise differ")


def plot_verified_event(run, event, source, destination):
    """Render one previously verified summary event and return its figure provenance."""
    run, source, destination = Path(run), Path(source), Path(destination)
    if destination.suffix.lower() != ".png" or destination.exists():
        raise ValueError("Choose a new output filename ending in .png")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        data, entry, native, signal, baseline = load_reconstruction(run, event, source, Path(scratch))
        view = _display_data(data, entry, signal, baseline)
        limit = _render(view, event, destination)
        return dict(
            id=event["id"],
            file=destination.name,
            figure_sha256=sha256(destination),
            source_sha256=entry["source_sha256"],
            prediction_sha256=native.get("prediction_sha256"),
            has_model=signal is not None,
            shape=list(data.e.raw.shape),
            grid=entry["grid"],
            usable_channels=len(data.indices),
            color_limit=limit,
            time_bins_per_display_bin=view["time_step"],
            channels_per_display_bin=view["freq_step"],
            normalization="Spectra show baseline-subtracted channel noise units. The profile uses inverse-variance weights in input units.",
        )


def plot_event(run, event_id, source, destination):
    """Render an event from a verified run and return the output PNG path."""
    from .batch import verify

    run = Path(run)
    event = find_event(verify(run), event_id)
    plot_verified_event(run, event, source, destination)
    return Path(destination)
