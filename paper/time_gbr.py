"""Run time of SRIC-GBR on the all-dataset fixed split (leakage-free evaluation), the figure quoted in Section 3.2.

Building the 161 inputs of every row (from the stored curves and statistics, file loading included) and the fit with
prediction are timed separately; the fit with prediction starts from the prepared input arrays and ends with the
predictions of the test rows.  Five repetitions; the thread count is that of OMP_NUM_THREADS.

  OMP_NUM_THREADS=4 python paper/time_gbr.py      -> paper/results/gbr_timing.json
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "ic_study"))


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main(reps: int = 5) -> dict:
    import registry
    from mtlsoh.data import build_split
    from sklearn.ensemble import HistGradientBoostingRegressor
    t0 = time.perf_counter()
    base = build_split("all", normalization="train-stats")
    sp = registry.build_input_split("all", "train-stats", "ic+dic+f16+df16", "w38", split=base)
    tr, te = sp["train_all"], sp["test"]
    xtr, ytr, xte = tr.x1.astype(np.float64), tr.y1.astype(np.float64), te.x1.astype(np.float64)
    build = time.perf_counter() - t0
    fits = []
    for _ in range(reps):
        t1 = time.perf_counter()
        m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=False, random_state=0)
        p = m.fit(xtr, ytr).predict(xte)          # the trees of SRIC-GBR (paper/gbr_baselines.py)
        fits.append(time.perf_counter() - t1)
    y = te.y1.astype(np.float64)
    out = dict(cpu=cpu_name(), threads=os.environ.get("OMP_NUM_THREADS"), n_train_rows=int(xtr.shape[0]),
               n_inputs=int(xtr.shape[1]), n_test_rows=int(xte.shape[0]), build_inputs_s=round(build, 2),
               fit_predict_s=[round(f, 2) for f in fits], fit_predict_median_s=round(float(np.median(fits)), 2),
               test_MAPE=100 * float(np.mean(np.abs(p - y) / np.abs(y))))
    with open(os.path.join(HERE, "results", "gbr_timing.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    print(json.dumps(main()))
