"""Score sub-band challengers and check the required number of time profiles."""

import time

from .refinement import noise_units, select
from .spectral_split import refine as spectral_refine
from .temporal_selection import reduce_pulses


def stage(row):
    return {key: row[key] for key in ("name", "n", "scatter")}


def refine(d, rows, incumbent):
    started = time.monotonic()
    periodic = d.c.get("periodic")
    units = None if periodic else noise_units(d)
    selected = select(rows, incumbent, d.c, units)
    stages = {"fast": stage(incumbent), "pool": stage(selected)}
    deadline = started + 12.0 if periodic else float("inf")
    if not periodic:
        d.c.update(d.c["bounded_refinement_work"])
    receipt = dict(stages=stages, refinement_noise_units=units,
                   work_limits=None if periodic else dict(d.c["bounded_refinement_work"]))
    spectral_start = time.monotonic()
    # Allocate a separate deterministic budget and report cumulative work.
    original_budget = d.e.budget
    d.e.budget = {"evaluations": 0, "native_work": 0}
    try:
        selected, spectral_review = spectral_refine(d, rows, selected, deadline, units=units)
        spectral_review["work"] = dict(d.e.budget)
    finally:
        for key, value in d.e.budget.items():
            original_budget[key] += value
        d.e.budget = original_budget
    stages["spectral"] = stage(selected)
    receipt["spectral_review"] = spectral_review
    receipt["spectral_seconds"] = time.monotonic() - spectral_start
    if not periodic and selected["n"] > 1:
        temporal_start = time.monotonic()
        selected, receipt["temporal_selection"] = reduce_pulses(d, rows, selected)
        receipt["temporal_selection"]["seconds"] = time.monotonic() - temporal_start
        stages["temporal"] = stage(selected)
    receipt["elapsed_seconds"] = time.monotonic() - started
    return selected, receipt
