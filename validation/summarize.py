"""Compare paired runs on the 400–800 MHz grids in injections.py and stress.py."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from injections import DT, K, SPAN


def index(rows):
    result = {}
    for row in rows:
        if row["id"] in result:
            raise ValueError("Duplicate injection ID")
        result[row["id"]] = row
    return result


def quantiles(samples):
    if not samples:
        return None
    median, p95 = np.percentile(samples, [50, 95]).round(6).tolist()
    return {"median": median, "p95": p95}


def match_pulses(times, fitted):
    # Windows are disjoint since each radius is < half the nearest separation.
    for i, time in enumerate(times):
        gap = min((abs(time-t) for j, t in enumerate(times) if i != j), default=np.inf)
        distance = np.abs(fitted-time)
        j = int(distance.argmin())
        if distance[j] <= min(2., 0.45*gap):
            yield i, j


def summarize(cases, path):
    with path.open(encoding="utf-8") as f:
        run = index(map(json.loads, f))
    if not cases or run.keys() != cases.keys():
        raise ValueError("Measurement IDs differ from the injection roster")

    by_case = {}
    arrival, width, dm, tau = [], [], [], []
    positive = zero = 0
    spurious_tau = []
    accepted = []
    for key, case in cases.items():
        truth = json.loads(case["truth"])
        times = truth["times"]
        count = by_case.setdefault(case["case"], Counter(
            events=0, exact=0, exact_localized=0, over=0, under=0, unresolved=0,
            true_pulses=0, matched_pulses=0, single_splits=0))
        count.update(events=1, true_pulses=len(times))
        row = run[key]
        if row.get("status") != "provisional" or isinstance(row.get("error"), str):
            count["unresolved"] += 1
            continue
        accepted.append(row)
        n, x = row["n"], np.asarray(row["x"])
        parts = x[:5*n].reshape(n, 5)
        pairs = list(match_pulses(times, parts[:, 1]))
        count["matched_pulses"] += len(pairs)
        count["single_splits"] += int(n > 1 and len(times) == 1)
        count["exact_localized"] += int(n == len(times) == len(pairs))
        outcome = "exact" if n == len(times) else ("over" if n > len(times) else "under")
        count[outcome] += 1
        for i, j in pairs:
            arrival.append(abs(parts[j, 1] - times[i]))
            width.append(abs(np.exp(parts[j, 2]) - truth["widths"][i]))
        # The fitted DM coordinate is the sweep between outer channel centres.
        span = SPAN
        if "channels" in truth:
            half = 200. / truth["channels"]
            span = (400. + half)**-2 - (800. - half)**-2
        dm.append(abs(x[5*n] * DT / (K * span) - truth["dm"]))
        fitted_tau = np.exp(x[-1]) if row["scatter"] else 0.
        if truth["tau"] > 0:
            positive += int(row["scatter"])
            tau.append(abs(fitted_tau - truth["tau"]))
        else:
            zero += 1
            if row["scatter"]:
                spurious_tau.append(fitted_tau)

    totals = Counter()
    for counts in by_case.values():
        totals.update(counts)
    measured = [r for r in run.values() if "peak_mib" in r]
    return {
        "counts": totals,
        "accepted": len(accepted),
        "matched_arrival_abs_error_bins": quantiles(arrival),
        "matched_sigma_abs_error_bins": quantiles(width),
        "residual_dm_abs_error_pc_cm3": quantiles(dm),
        "scattering": dict(positive_cases=len(tau), selected_when_positive=positive,
                           abs_error_bins_when_positive=quantiles(tau),
                           zero_cases=zero, selected_when_zero=len(spurious_tau),
                           spurious_tau_bins=quantiles(spurious_tau),
                           spurious_tau_at_least_one_bin=int(np.sum(np.asarray(spurious_tau) >= 1))),
        "relative_signal_error": quantiles([r["error"] for r in accepted]),
        "normalized_residual_rms": quantiles([r["rms"] for r in accepted]),
        "max_abs_residual_profile": quantiles([r["max_profile"] for r in accepted]),
        "analytic_stops": Counter(r["stop"] for r in accepted),
        "active_bounds_events": sum(bool(r["bounds"]) for r in accepted),
        "runtime": dict(measured=len(measured),
                        fit_wall_s=quantiles([r["seconds"] for r in measured]),
                        fit_and_export_wall_s=quantiles([r["total"] for r in measured])),
        "memory": dict(workers=len({r["pid"] for r in measured}),
                       max_worker_peak_MiB=round(max(r["peak_mib"] for r in measured), 3) if measured else None),
        "by_case": by_case,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    with args.cases.open(newline="", encoding="utf-8-sig") as f:
        cases = index(csv.DictReader(f))
    result = {name: summarize(cases, path) for name, path in
              (("before", args.before), ("after", args.after))}
    print(json.dumps(result, indent=2, allow_nan=False))
