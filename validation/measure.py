"""Time default fitting and export on a local CSV roster. Does not retain any pixels."""
import os
import csv
import json
import multiprocessing as mp
import sys
import tempfile
import time
import traceback
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import psutil

from burstsurveyor.science.fit import fit_event, export_event


def peak_mib():
    if os.name == "nt":
        return psutil.Process().memory_info().peak_wset/2**20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 1024)


def run(r):
    info = dict(id=r["id"], pid=os.getpid(), human=r.get("human"))
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(r["path"])
            out = Path(tmp) / "model.npz"
            cpu_start = time.process_time()
            start = time.perf_counter()
            fit = fit_event(path, None)
            elapsed = time.perf_counter() - start
            export = export_event(path, fit, out, None)
            total = time.perf_counter() - start
            info['cpu_seconds'] = time.process_time()-cpu_start
            if r.get("sha256") and fit["source_sha256"] != r["sha256"]:
                raise ValueError("source mismatch")
            review = fit.get("bounded_review") or {}
            selection = review.get("temporal_selection", {})
            info.update(seconds=elapsed, total=total, status=export["status"],
                        peak_mib=peak_mib(),
                        stages=fit["stage_seconds"], failures=fit["failures"],
                        before=selection.get("initial_count"), stages_n=review.get("stages"),
                        decision=selection.get("status"), reason=selection.get("reason"),
                        rejection=export.get("rejected_reduction"), peak=fit.get("residual_peak"))
            if export["status"] == "provisional":
                row = export["selected"]
                info.update(n=row["n"], scatter=row["scatter"], x=row["x"],
                            stop=export["analytic_incumbent"]["termination"],
                            bounds=export["analytic_incumbent"]["active_bounds"],
                            gain=export["selected_score"]["stored_gain"])
                with np.load(path,allow_pickle=False) as a, np.load(out,allow_pickle=False) as b:
                    channels = b["channels"]
                    y = a["data_full"][channels].astype(float)
                    y -= y.mean(axis=1, keepdims=True)
                    signal = b["prediction"][channels].astype(float)
                    signal -= signal.mean(axis=1, keepdims=True)
                    # Same raw first-difference scale in each run, independent of fit.
                    noise = np.median(np.abs(np.diff(y, axis=1)),axis=1)/0.95387255
                    ii = noise > 0
                    z = (y-signal)[ii]/noise[ii,None]
                    info.update(nchan=len(z), rms=float(np.sqrt((z*z).mean())),
                                max_profile=float(abs(z.sum(0)).max()/np.sqrt(len(z))))
                    if "truth" in a:
                        err = (signal-a["truth"][channels])
                        err -= err.mean(axis=1,keepdims=True)
                        info["error"] = float(np.linalg.norm(err)/np.linalg.norm(a["truth"][channels]))
            else:
                info["reasons"] = export.get("reasons")
    except Exception:
        info.update(error=traceback.format_exc())
    return info


if __name__ == "__main__":
    roster, dest, workers = sys.argv[1:]
    with open(roster,encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with mp.Pool(int(workers)) as pool, open(dest,"x",encoding="utf-8") as f:
        for info in pool.imap_unordered(run,rows):
            print(json.dumps(info,allow_nan=False), file=f,flush=True)
