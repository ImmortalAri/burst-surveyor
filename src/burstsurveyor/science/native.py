"""Evaluate, check, and export a selected reconstruction on the acquisition grid."""

import contextlib
from functools import lru_cache
import hashlib
from importlib.metadata import version
import inspect
import io
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .amplitudes import nonnegative_scales


VERSION = "burstsurveyor-native-1"
PARITY_LIMIT = 0.01
INTERNAL_VERSION = "burstsurveyor-internal-1"


def _measured(timings, label, function, *args, **kwargs):
    started = time.perf_counter()
    try:
        return function(*args, **kwargs)
    finally:
        timings[label] += time.perf_counter() - started


def _parameters(row, coords, normalize_pbf):
    x = np.asarray(row["x"], dtype=float)
    n = row["n"]
    physical = coords.parameters(x, n, row["scatter"])
    parts = x[: 5 * n].reshape(n, 5)
    if row["scatter"] and not normalize_pbf:
        log_amplitude = parts[:, 0] - np.log(2.0) - x[-1]
    else:
        log_amplitude = parts[:, 0] - 0.5 * np.log(2 * np.pi) - parts[:, 2]
    return dict(
        amplitude=(log_amplitude / np.log(10.0)).tolist(),
        arrival_time=physical["arrival_seconds_relative"],
        burst_width=physical["gaussian_sigma_seconds"],
        spectral_index=physical["spectral_index"],
        spectral_running=physical["spectral_running"],
        scattering_timescale=[float(physical["tau_seconds"])] * n,
        scattering_index=[-4.0] * n,
        dm=[float(physical["residual_dm_pc_cm3"])] * n,
        dm_index=[-2.0] * n,
        ref_freq=[float(physical["reference_mhz"])] * n,
    )


def _components(model_class, parameters, freq, time_s, n, quadrature):
    # Factor_freq_upsample=1 evaluates the actual centres, even across a mask
    # gap or descending band. Upstream reads freq[1] to initialize its grid.
    count = len(freq)
    if count == 1:
        freq = np.r_[freq, freq[0] + 0.001]
        if time_s.ndim == 2:
            time_s = np.repeat(time_s, 2, axis=0)
    model = model_class(
        freq,
        time_s,
        is_dedispersed=True,
        num_components=n,
        factor_time_upsample=quadrature,
        factor_freq_upsample=1,
    )
    model.update_parameters(parameters)
    with contextlib.redirect_stdout(io.StringIO()):
        model.compute_model()
    components = model.spectrum_per_component[:count]
    if not np.isfinite(components).all():
        raise ValueError("nonfinite FitBurst model")
    return components


def _internal_components(x, n, scatter, coords, channels, t, pulse_fn):
    """Evaluate each analytic component on the original bin edges."""
    # Every component shares the residual DM and (when fitted) the scattering time.
    shared = x[5 * n :]
    parts = np.empty((len(channels), len(t), n))
    for i in range(n):
        component = np.concatenate((x[5 * i : 5 * i + 5], shared))
        parts[:, :, i] = pulse_fn(component, 1, scatter, coords, channels, t)[0]
    return parts


def _score(data, row, quadrature, pulse_fn, model_class, normalize_pbf, moments=None):
    gains = np.zeros(2)
    integrated = np.zeros(2)
    exported_gains = np.zeros(2)
    energy = difference = 0.0
    prediction = np.full(data.e.raw.shape, np.nan, dtype=np.float32)
    baseline = np.full(len(data.e.raw), np.nan)
    x = np.asarray(row["x"], dtype=float)
    n = row["n"]
    parameters = _parameters(row, data.e.coords, normalize_pbf) if model_class is not None else None
    time_s = data.t * data.e.coords.dt
    amplitudes = np.asarray(row.get("channel_amplitudes"))
    tile = max(1, min(16, 250000 // (len(time_s) * n)))
    for start in range(0, len(data.indices), tile):
        ii = data.indices[start : start + tile]
        if model_class is None:
            parts = _internal_components(x, n, row["scatter"], data.e.coords, ii, data.t, pulse_fn)
        elif getattr(data.e.coords, 'period_bins', None) is None:
            sample_times = time_s
            offsets = getattr(data.e.coords, "channel_time_offset_bins", None)
            if offsets is not None:
                sample_times = time_s[None, :] + offsets[ii, None] * data.e.coords.dt
            parts = _components(model_class, parameters, data.e.frequency[ii], sample_times, n, quadrature)
        else:
            from .model import periodic_images
            period_s = data.e.coords.period_bins * data.e.coords.dt
            parts = np.zeros((len(ii), len(time_s), n))
            for image in periodic_images(x,n,row['scatter'],data.e.coords,ii,data.t):
                translated = dict(parameters)
                translated['arrival_time'] = [v-image*period_s for v in parameters['arrival_time']]
                parts += _components(model_class, translated, data.e.frequency[ii], time_s, n, quadrature)
        if "channel_amplitudes" in row:
            parts *= amplitudes[start:start+len(ii), None, :]
        signal = parts.sum(axis=2)
        prediction[ii] = signal
        stored = prediction[ii].astype(float)
        if not np.isfinite(stored).all():
            raise ValueError("native signal exceeds prediction storage range")
        baseline[ii] = data.base[ii] - stored.mean(axis=1)
        stored -= stored.mean(axis=1, keepdims=True)
        signal -= signal.mean(axis=1, keepdims=True)
        if "channel_amplitudes" in row:
            from .scintillation import prediction as profiled_prediction
            canonical = profiled_prediction(data, row, ii)
        else:
            canonical = pulse_fn(x, n, row["scatter"], data.e.coords, ii, data.t)[0]
        canonical -= canonical.mean(axis=1, keepdims=True)
        y = data.e.raw[ii] - data.base[ii, None]
        if moments is not None:
            parts -= parts.mean(axis=1, keepdims=True)
        for k, variance in enumerate((data.var, data.rms_var)):
            vari = variance[ii, None]
            gains[k] += np.sum(signal * (2 * y - signal) / vari)
            exported_gains[k] += np.sum(stored * (2 * y - stored) / vari)
            integrated[k] += np.sum(canonical * (2 * y - canonical) / vari)
            if moments is not None:
                weight = 1 / np.sqrt(vari)
                design = (parts * weight[:, :, None]).reshape(-1, n)
                moments[0][k] += design.T @ design
                moments[1][k] += design.T @ (y * weight).ravel()
        difference += np.sum((canonical - signal) ** 2 / data.var[ii, None])
        energy += np.sum(canonical**2 / data.var[ii, None])
    rmse = np.sqrt(difference / max(1e-12, energy))
    if not np.isfinite([*gains, *integrated, *exported_gains, rmse]).all():
        raise ValueError("nonfinite official/canonical score")
    score = dict(
        gain=float(gains[0]),
        rms_gain=float(gains[1]),
        stored_gain=float(exported_gains[0]),
        stored_rms_gain=float(exported_gains[1]),
        canonical_gain=float(integrated[0]),
        canonical_rms_gain=float(integrated[1]),
        relative_model_rmse=float(rmse),
    )
    return (score, prediction, baseline)


def _check_data(data, row):
    x = np.asarray(row["x"], dtype=float)
    n = row["n"]
    if (
        not isinstance(n, (int, np.integer))
        or isinstance(n, bool)
        or n < 1
        or not isinstance(row["scatter"], (bool, np.bool_))
        or x.shape != (5 * n + 1 + int(row["scatter"]),)
        or not np.isfinite(x).all()
    ):
        raise ValueError("invalid canonical parameter row")
    if not data.e.grid["is_dedispersed"]:
        raise ValueError("requires a dedispersed acquisition grid")
    if (
        not np.array_equal(data.e.frequency, data.e.coords.frequency)
        or np.any(data.e.frequency <= 0)
        or not np.isfinite(data.e.frequency).all()
        or data.e.coords.dt <= 0
        or not np.isfinite(data.e.coords.dt)
    ):
        raise ValueError("invalid native frequency or time coordinates")
    if not np.array_equal(data.t, np.arange(data.e.raw.shape[1])) or len(data.t) < 2:
        raise ValueError("requires the full native time grid")
    if len(data.indices) == 0:
        raise ValueError("empty fitting mask")
    for variance in (data.var[data.indices], data.rms_var[data.indices]):
        if not np.isfinite(variance).all() or np.any(variance <= 0):
            raise ValueError("invalid fitting variance")
    if not np.isfinite([row["gain"], row["rms_gain"]]).all() or row["gain"] <= 0:
        raise ValueError("invalid canonical anchor gains")


def _parity_reasons(score):
    reasons = []
    if score["relative_model_rmse"] > PARITY_LIMIT:
        reasons.append("profiled official/canonical model RMSE exceeds 1%")
    for field in ("gain", "rms_gain"):
        integrated = score["canonical_" + field]
        if score[field] < integrated - PARITY_LIMIT * max(abs(integrated), 1.0):
            reasons.append(
                "official " + field + " falls below canonical parity tolerance"
            )
        if abs(score["stored_" + field] - score[field]) > 1e-5 * max(
            1.0, abs(score[field])
        ):
            reasons.append(
                "float32 artifact " + field + " differs from official rendering"
            )
    return reasons


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=1)
def _backend_receipt(model_class):
    source = Path(inspect.getfile(model_class)).resolve()
    package = source.parents[1]
    bundle = hashlib.sha256()
    paths = sorted(
        (path for path in package.rglob("*") if path.suffix in (".py", ".yaml", ".yml"))
    )
    for path in paths:
        bundle.update(path.relative_to(package).as_posix().encode("utf8") + b"\x00")
        bundle.update(bytes.fromhex(_hash(path)))
    return dict(
        backend_version=version("fitburst"),
        backend_source_sha256=_hash(source),
        backend_bundle_sha256=bundle.hexdigest(),
    )


def _publish(path, arrays):
    # Publish only a complete artifact. Concurrent identical retries are safe.
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, delete=False, prefix=".native-", suffix=".tmp"
        ) as handle:
            tmp_name = handle.name
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        temporary = Path(tmp_name)
        digest = _hash(temporary)
        try:
            if os.name == "nt":
                # Windows rename fails atomically if the destination exists.
                os.rename(temporary, path)
            else:
                os.link(temporary, path)
        except FileExistsError:
            if _hash(path) != digest:
                raise FileExistsError(
                    "refusing to replace conflicting native prediction: " + str(path)
                ) from None
        return digest
    finally:
        if tmp_name is not None:
            Path(tmp_name).unlink(missing_ok=True)


def reduction_guard(data, parent, candidate, *, pixels=None, score=None):
    """Check a smaller model during search and again on the exported pixels."""
    from .pulse_coverage import assess, assess_pixels, catalogue, residual_degradation
    from .refinement import noise_units

    # A fixed fractional loss alone penalizes faint bursts. Allow the same
    # cost per removed five-parameter pulse as the forward search, in noise
    # units. This is an empirical safeguard, not a likelihood-ratio test.
    fraction = 1 - data.c["temporal_selection"]["retained_gain"]
    cost = 5 * (parent["n"] - candidate["n"]) * data.c["selection_penalty"]
    fields = ("gain", "rms_gain")
    allowance = {
        k: float(max(fraction * parent[k], cost * unit))
        for k, unit in zip(fields, noise_units(data))
    }
    gains = candidate if score is None else {k: score["stored_" + k] for k in fields}
    gains_pass = all(np.isfinite(gains[k]) and gains[k] > 0
                     and gains[k] >= parent[k] - allowance[k] for k in fields)
    if pixels is None:
        # Both checks can render the candidate in tiles during selection.
        coverage = assess(data, candidate, catalogue(data))
        residual = residual_degradation(data, parent, candidate)
    else:
        coverage = assess_pixels(data, pixels)
        residual = residual_degradation(data, parent, pixels)
    return dict(passed=gains_pass and coverage["passed"] and residual["passed"],
                gain_allowance=allowance, gains_pass=gains_pass,
                coverage=coverage, residual=residual)


def finalize(data, selected, prediction_path, *, pulse_fn, source_sha256, export_backend="fitburst",
             simplification_parent=None):
    """Finalize one winner on identical pixels and weights.

    Return a JSON-safe receipt. A refused or unresolved result publishes nothing.
    Filesystem errors propagate so the coordinator cannot seal an incomplete run.
    Use a unique per-event .npz destination with an existing parent directory.
    """
    if export_backend not in ("fitburst", "internal"):
        raise ValueError(f"Unknown export backend: {export_backend}")
    internal = export_backend == "internal"
    if internal and getattr(data.e.coords, "period_bins", None) is not None:
        raise ValueError("Internal export requires burst mode")
    profiled = selected is not None and selected.get("model") == "channel-amplitudes-v1"
    artifact_version = INTERNAL_VERSION if internal else VERSION
    start = time.perf_counter()
    stage_seconds = dict(
        incumbent_render_seconds=0.0,
        amplitude_solve_seconds=0.0,
        amplitude_pricing_seconds=0.0,
        conditional_render_seconds=0.0,
        publish_seconds=0.0,
    )
    path = Path(prediction_path)
    if path.suffix.lower() != ".npz":
        raise ValueError("expected an .npz artifact destination")
    if (
        not isinstance(source_sha256, str)
        or len(source_sha256) != 64
        or any(c not in "0123456789abcdef" for c in source_sha256)
    ):
        raise ValueError("expected lowercase raw NPZ SHA-256")
    receipt = dict(
        version=artifact_version,
        export_backend=export_backend,
        status="refused",
        certified=False,
        source_sha256=source_sha256,
        channel_screening=getattr(data, "channel_screening", None),
        official_incumbent=None,
        selected_score=None,
        reasons=[],
        prediction=None,
        official_geometry_trials=0,
        native_model_passes=0,
        stage_seconds=stage_seconds,
    )
    if selected is None:
        return receipt | dict(
            status="unresolved",
            reasons=["no selected raw-only candidate"],
            elapsed_s=time.perf_counter() - start,
        )
    try:
        _check_data(data, selected)
        if internal:
            from .. import __version__

            model_class = None
            # Express fitburst_parameters in the pinned unnormalized PBF convention.
            # The analytic pulse is evaluated directly from the canonical parameters.
            normalize_pbf = False
            receipt.update(
                backend_version=__version__,
                backend_source_sha256=_hash(Path(inspect.getfile(pulse_fn))),
                model_integration="analytic bin edges",
            )
        else:
            from fitburst.analysis.model import SpectrumModeler
            from fitburst.backend import general

            model_class = SpectrumModeler
            normalize_pbf = bool(general["flags"]["normalize_pbf"])
            receipt.update(**_backend_receipt(model_class))
        receipt.update(
            normalize_pbf=normalize_pbf,
            analytic_incumbent=dict(
                gain=float(selected["gain"]),
                rms_gain=float(selected["rms_gain"]),
                termination=selected.get("termination"),
                name=selected.get("name"),
                active_bounds=selected.get("active_bounds"),
            ),
        )
        n = int(selected["n"])
        row = dict(
            n=n, scatter=bool(selected["scatter"]), x=np.asarray(selected["x"]).tolist()
        )
        if profiled:
            amplitudes = np.asarray(selected["channel_amplitudes"])
            if (not np.array_equal(selected["amplitude_channels"], data.indices)
                    or amplitudes.shape != (len(data.indices), n)
                    or not np.all(np.isfinite(amplitudes) & (amplitudes >= 0))
                    or np.any(np.asarray(row["x"][:5*n]).reshape(n, 5)[:, [0,3,4]])):
                raise ValueError("invalid unit profiles or channel amplitudes")
            row.update(model=selected["model"], amplitude_channels=data.indices.tolist(),
                       channel_amplitudes=amplitudes.tolist())
        quadrature = None
        if not internal:
            narrowest = np.exp(min(row["x"][2 : 5 * n : 5]))
            quadrature = min(64, max(8, int(np.ceil(3 / max(0.01, narrowest)))))
        receipt.update(
            quadrature=quadrature, native_model_passes=1, challenger_selected=False,
            period_s=data.e.grid.get("period_s") if getattr(data.e.coords,"period_bins",None) else None,
            periodic_model="sum of translated upstream FitBurst profiles" if getattr(data.e.coords,"period_bins",None) else None
        )
        moments = (np.zeros((2, n, n)), np.zeros((2, n)))
        fields = ("gain", "rms_gain")
        with threadpool_limits(1):
            control, prediction, baseline = _measured(
                stage_seconds,
                "incumbent_render_seconds",
                _score,
                data,
                row,
                quadrature,
                pulse_fn,
                model_class,
                normalize_pbf,
                None if profiled else moments,
            )
            reasons = _parity_reasons(control)
            for field in fields:
                if not np.isclose(
                    control["canonical_" + field], selected[field], rtol=1e-8, atol=1e-6
                ):
                    reasons.append(
                        "replayed canonical " + field + " differs from supplied winner"
                    )
            receipt.update(official_incumbent=control)
            if reasons:
                return receipt | dict(
                    reasons=reasons, elapsed_s=time.perf_counter() - start
                )
            score = control
            if not profiled:
                try:
                    scales = _measured(
                        stage_seconds,
                        "amplitude_solve_seconds",
                        nonnegative_scales,
                        moments[0][0],
                        moments[1][0],
                    )
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    # A failed optional challenge cannot displace a verified incumbent.
                    scales = np.ones(n)
                    receipt.update(challenger_error=str(exc))
                pricing_started = time.perf_counter()
                priced = {
                    field: float(2 * scales @ rhs - scales @ gram @ scales)
                    for field, gram, rhs in zip(fields, *moments)
                }
                if not np.isfinite([*scales, *priced.values()]).all():
                    scales = np.ones(n)
                    priced = {field: control[field] for field in fields}
                    receipt.update(challenger_error="nonfinite fixed-amplitude proposal")
                margins = {field: max(1.0, 0.001 * abs(control[field])) for field in fields}
                receipt.update(
                    amplitude_scales=scales.tolist(),
                    priced_amplitudes=priced,
                    required_gains=margins,
                )
                stage_seconds["amplitude_pricing_seconds"] += (
                    time.perf_counter() - pricing_started
                )
                if all(priced[k] > control[k] + margins[k] for k in fields):
                    x = np.asarray(row["x"], dtype=float)
                    x[: 5 * n : 5] += np.log(scales)
                    proposal = row | dict(x=x.tolist())
                    receipt.update(native_model_passes=2)
                    try:
                        trial, trial_prediction, trial_baseline = _measured(
                            stage_seconds,
                            "conditional_render_seconds",
                            _score,
                            data,
                            proposal,
                            quadrature,
                            pulse_fn,
                            model_class,
                            normalize_pbf,
                        )
                        matched = all(
                            (
                                np.isclose(trial[k], priced[k], rtol=1e-08, atol=1e-08)
                                for k in fields
                            )
                        )
                        rejections = _parity_reasons(trial)
                        if not matched:
                            rejections.append(
                                "official amplitude replay disagrees with priced gain"
                            )
                        if not all(trial[k] > control[k] + margins[k] for k in fields):
                            rejections.append(
                                "official amplitude replay lacks material dual-gain improvement"
                            )
                        receipt.update(
                            official_challenger=trial,
                            challenger_price_matched=bool(matched),
                            challenger_rejections=rejections,
                            challenger_selected=not rejections,
                        )
                        if not rejections:
                            row, score, prediction, baseline = (
                                proposal,
                                trial,
                                trial_prediction,
                                trial_baseline,
                            )
                    except (
                        ValueError,
                        ArithmeticError,
                        RuntimeError,
                        np.linalg.LinAlgError,
                    ) as exc:
                        receipt.update(challenger_error=str(exc))
        receipt.update(
            selected=dict(row, termination=selected.get("termination"),
                          active_bounds=selected.get("active_bounds", [])),
            selected_score=score,
            fitburst_parameters=_parameters(row, data.e.coords, normalize_pbf),
        )
    except (
        ImportError,
        ValueError,
        ArithmeticError,
        RuntimeError,
        np.linalg.LinAlgError,
    ) as exc:
        return receipt | dict(
            reasons=[type(exc).__name__ + ": " + str(exc)],
            elapsed_s=time.perf_counter() - start,
        )
    if simplification_parent is not None:
        receipt["temporal_guard"] = reduction_guard(
            data, simplification_parent, row, pixels=prediction, score=score
        )
        if not receipt["temporal_guard"]["passed"]:
            return receipt | dict(reasons=["Reduced reconstruction failed its native pulse check"],
                                  elapsed_s=time.perf_counter() - start)
    mask = np.zeros(len(data.e.raw), dtype=bool)
    mask[data.indices] = True
    arrays = dict(
        prediction=prediction,
        baseline=baseline,
        variance=data.var,
        rms_variance=data.rms_var,
        channels=data.indices,
        channel_mask=mask,
        offburst_time_mask=data.noise_time,
        frequency=data.e.frequency,
        time_s=data.t * data.e.coords.dt,
        times_bin0=np.float64(data.e.grid["times_bin0"]),
        freqs_bin0=np.float64(data.e.grid["freqs_bin0"]),
        res_time=np.float64(data.e.grid["res_time"]),
        res_freq=np.float64(data.e.grid["res_freq"]),
        source_sha256=np.array(source_sha256),
        version=np.array(artifact_version),
    )
    if profiled:
        arrays.update(channel_amplitudes=amplitudes, spectral_model=np.array(row["model"]))
        receipt.update(spectral_model=row["model"], physical_components_certified=False,
                       spectral_parameters_note="Unit spectral placeholders. Use selected.channel_amplitudes in amplitude_channels order.")
        receipt["fitburst_parameters"]["spectral_model"] = row["model"]
    offsets = getattr(data.e.coords, "channel_time_offset_bins", None)
    if offsets is not None:
        arrays["channel_time_offset_s"] = offsets * data.e.coords.dt
        receipt["time_grid"] = "per-channel constant offsets"
    digest = _measured(stage_seconds, "publish_seconds", _publish, path, arrays)
    return receipt | dict(
        status="provisional",
        prediction=path.name,
        prediction_sha256=digest,
        elapsed_s=time.perf_counter() - start,
    )
