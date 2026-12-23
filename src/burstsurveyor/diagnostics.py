"""Conditional residual and parameter checks on a sealed native prediction."""

from pathlib import Path
import tempfile

import numpy as np
from scipy.signal import find_peaks

from .batch import verify
from .component_review import component_review
from .review import find_event, fit_checks, load_reconstruction
from ._storage import read
from .science import circular
from .science.pulse_coverage import assess_pixels, _smooth
from .science.residuals import CHECK_FLOOR, discover, evidence
from .spectral_review import spectral_review


def temporal_screen(data, signal):
    """Check the strongest positive and negative residuals on alternate channels."""
    train, check = data.indices[::2], data.indices[1::2]
    if min(len(train), len(check)) < 6:
        return dict(status="insufficient_channels", windows=[])
    windows = []
    for sign, label in ((1, "positive"), (-1, "negative")):
        window = discover(data, train, signal, sign=sign)
        if window is None:
            continue
        score = evidence(data, check, signal, window)
        if score is not None and sign * score >= CHECK_FLOOR:
            windows.append(dict(window, sign=label, check_score=sign * score))
    return dict(status="screened", windows=windows)


def component_omissions(data, signal):
    """Flag repeated peaks without a nearby model peak after checking residuals."""
    if signal is None:
        return dict(status="no_model", missing=[], evidence=[])
    if len(data.indices) < 12:
        return dict(status="insufficient_channels", missing=[], evidence=[])
    periodic = bool(getattr(data, "c", {}).get("periodic"))
    finder = circular.peaks if periodic else find_peaks
    coverage = assess_pixels(data, signal)
    checked, missing, profiles = [], [], {}
    mask = np.ones(data.e.length, bool)
    for feature in coverage["missing"]:
        lo, hi = feature["channel_bins"]
        if (lo, hi) not in profiles:
            ids = data.indices[(data.indices >= lo) & (data.indices < hi)]
            profile = np.zeros(data.e.length)
            for ii in data.e.tiles(ids):
                profile += (signal[ii] / data.var[ii, None]).sum(axis=0)
            profiles[lo, hi] = profile / np.sum(1 / data.var[ids])
        sigma = feature["smooth_sigma"]
        model = _smooth(profiles[lo, hi], mask, sigma, periodic)
        peaks, _ = finder(model, prominence=0.2 * feature["contrast"])
        center = feature["time_bin"]
        offsets = circular.distance(peaks, center, data.e.length) if periodic else abs(peaks - center)
        covered = bool(np.any(offsets <= max(2, 2 * sigma)))
        scores = [evidence(data, data.indices[f::2], signal, feature) for f in (0, 1)]
        repeated = all(s is not None and s >= CHECK_FLOOR for s in scores)
        item = dict(feature, model_peak_present=covered, residual_fold_scores=scores,
                    omission_alert=not covered and repeated)
        checked.append(item)
        if item["omission_alert"]:
            missing.append(item)
    return dict(status="checked", missing=missing, evidence=checked,
                replicated_observed_features=len(coverage["evidence"]))


def diagnose(run, event_id, source):
    """Report potential model failures without changing the fit or pulse count."""
    run = Path(run)
    event = find_event(verify(run), event_id)
    if event["status"] not in {"provisional", "unresolved"}:
        return dict(event_id=event_id, disposition=event["status"], reasons=event["reasons"])
    with tempfile.TemporaryDirectory() as tmp:
        data, entry, native, signal, _ = load_reconstruction(run, event, source, Path(tmp))

    checks = fit_checks(event, native, read(run / event["primary_receipt"]))
    flags = checks["flags"]
    temporal = temporal_screen(data, signal)
    for window in temporal["windows"]:
        flags.append(window["sign"] + "_residual_island")
    omissions = component_omissions(data, signal)
    if omissions["missing"]:
        flags.append("possible_missing_component")
    if data.noise_uncertain:
        flags.append("uncertain_offburst_noise")
    screening = getattr(data, "channel_screening", None)
    if screening and screening["status"] == "skipped_safety_cap":
        flags.append("channel_mask_needs_review")
    frequency = spectral_review(data, signal)
    flags.extend(frequency["flags"])
    geometry = None
    if signal is not None:
        offsets = entry.get("channel_time_offset_s")
        geometry = component_review(
            native["fitburst_parameters"], data.e.frequency[data.indices], data.t * data.e.coords.dt,
            periodic=data.c["periodic"],
            channel_time_offset_s=offsets[data.indices] if offsets is not None else None,
        )
        flags.extend(geometry["flags"])
    return dict(
        schema_version=1,
        event_id=event_id,
        source_sha256=entry["source_sha256"],
        usable_channels=len(data.indices),
        offburst_bins=int(data.noise_time.sum()),
        **checks,
        component_review=geometry,
        scattering_assessment=native.get("scattering_assessment"),
        spectral_diagnostic=frequency,
        channel_screening=screening,
        temporal_screen=temporal,
        component_omissions=omissions,
        note="Checks are conditional on the fitted model. Scores from searched windows are uncalibrated.",
    )
