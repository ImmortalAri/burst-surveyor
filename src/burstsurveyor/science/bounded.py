"""Select bounded challengers after common and alternate RMS native scoring."""

import time
import numpy as np
from .objective import score
from .proposals import propose
from .refinement import noise_units, select


def central_candidate(d, row):
    n, scatter = (row["n"], row["scatter"])
    x = np.asarray(row["x"], dtype=float)
    if not isinstance(n, int) or not 1 <= n <= d.c["max_components"]:
        raise ValueError("Invalid proposal component count")
    if (
        not isinstance(scatter, bool)
        or len(x) != 5 * n + 1 + int(scatter)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid proposal parameters")
    candidate = dict(row)
    candidate["gain"], candidate["rms_gain"], candidate["energy"] = score(d, candidate)
    if not np.isfinite(
        [candidate["gain"], candidate["rms_gain"], candidate["energy"]]
    ).all():
        raise ValueError("Nonfinite central score")
    candidate.setdefault("name", "bounded_proposal")
    candidate.setdefault("termination", "proposal")
    candidate.setdefault("active_bounds", [])
    return candidate


def stage(row):
    return {key: row[key] for key in ("name", "n", "scatter")}


def refine(d, rows, incumbent, residual, *, source_sha256, residual_pair=None):
    started = time.monotonic()
    periodic = d.c.get("periodic")
    penalized = d.c.get("penalized_refinement", False)
    units = noise_units(d) if penalized else None
    selected = select(rows, incumbent, d.c, units)
    stages = {"fast": stage(incumbent), "pool": stage(selected)}
    if periodic:
        proposal_deadline = time.monotonic() + 12.0
        spectral_seconds = 12.0
    else:
        # Each hook has independent counters. Its candidate and iteration caps
        # remain in force even when the data fit within the evaluation budget.
        d.c.update(d.c["bounded_refinement_work"])
        proposal_deadline = float("inf")
        spectral_seconds = float("inf")
    receipt = dict(
        mode="bounded",
        stages=stages,
        penalized_refinement=penalized,
        refinement_noise_units=units,
        hook_seconds=12.0 if periodic else None,
        work_limits=None if periodic else dict(d.c["bounded_refinement_work"]),
        status="pool_only",
        fast_gain=incumbent["gain"],
        fast_rms_gain=incumbent["rms_gain"],
    )
    if selected["n"] == 1 or (residual is not None and residual >= 6):
        same = (
            selected["n"] == incumbent["n"]
            and selected["scatter"] == incumbent["scatter"]
            and np.array_equal(selected["x"], incumbent["x"])
        )
        proposal = propose(
            d,
            selected,
            proposal_deadline,
            source_sha256,
            residual_pair if same else None,
        )
        receipt["proposal"] = proposal
        challenger = proposal.get("challenger")
        if challenger:
            candidates = proposal["candidates"] if penalized else [challenger]
            checked = []
            for candidate in candidates:
                try:
                    checked.append(central_candidate(d, candidate))
                except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
                    receipt.update(status="proposal_rejected", error=str(exc))
            if checked:
                selected = select(checked, selected, d.c, units)
                rows.extend(checked)
                receipt["status"] = "proposal_checked"
    stages["proposal"] = stage(selected)
    from .spectral_split import refine as spectral_refine

    spectral_start = time.monotonic()
    original_budget = d.e.budget
    original_native = d.native_work
    original_evaluations = d.evaluations
    d.e.budget = {"evaluations": 0, "native_work": 0}
    d.native_work = 0
    d.evaluations = 0
    try:
        spectral_selected, spectral_review = spectral_refine(
            d, rows, selected, residual, time.monotonic() + spectral_seconds, units=units
        )
        spectral_review["work"] = dict(d.e.budget)
    finally:
        for key, value in d.e.budget.items():
            original_budget[key] = original_budget.get(key, 0) + value
        d.e.budget = original_budget
        d.native_work = original_native + d.native_work
        d.evaluations = original_evaluations + d.evaluations
    selected = spectral_selected if penalized else select([spectral_selected], selected, d.c, units)
    stages["spectral"] = stage(selected)
    receipt["spectral_review"] = spectral_review
    receipt["spectral_seconds"] = time.monotonic() - spectral_start
    if penalized and not periodic and selected["n"] > 1:
        from .temporal_selection import reduce_pulses
        temporal_start = time.monotonic()
        selected, receipt["temporal_selection"] = reduce_pulses(d, rows, selected)
        receipt["temporal_selection"]["seconds"] = time.monotonic() - temporal_start
        stages["temporal"] = stage(selected)
    receipt["elapsed_seconds"] = time.monotonic() - started
    receipt["selected_gain"] = selected["gain"]
    receipt["selected_rms_gain"] = selected["rms_gain"]
    return (selected, receipt)
