#!/usr/bin/env python
"""Sensitivity of SRIC-GBR to its (untuned) settings (paper, Appendix).

The proposed estimator uses scikit-learn's HistGradientBoostingRegressor with 500 iterations, learning rate 0.05 and
otherwise default settings, chosen before any result and never tuned.  This script refits it with other reasonable
settings, one change at a time, and reports the leakage-free fixed-split, battery-level CV and cross-protocol MAPE.
It is a robustness check made after the test results were known; nothing here is used to select or change the
estimator, and every variant is reported.

  OMP_NUM_THREADS=1 python paper/gbr_sensitivity.py [--workers 16] -> paper/results/gbr_sensitivity.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "ic_study"))

NORM = "train-stats"
BASE = dict(max_iter=500, learning_rate=0.05)
VARIANTS = {                                   # one change at a time from the proposed settings
    "proposed (500 iterations, learning rate 0.05)": {},
    "250 iterations, learning rate 0.1": dict(max_iter=250, learning_rate=0.1),
    "1000 iterations, learning rate 0.025": dict(max_iter=1000, learning_rate=0.025),
    "15 leaves per tree": dict(max_leaf_nodes=15),
    "63 leaves per tree": dict(max_leaf_nodes=63),
    "100 rows per leaf": dict(min_samples_leaf=100),
    "L2 regularisation 1.0": dict(l2_regularization=1.0),
    "absolute-error loss": dict(loss="absolute_error"),
}


def job(args):
    setting, variant = args
    import registry
    from mtlsoh.data import build_split
    from sklearn.ensemble import HistGradientBoostingRegressor
    base = registry.build_cv_split(setting, NORM) if setting.startswith("cv:") else build_split(setting, normalization=NORM)
    sp = registry.build_input_split(setting, NORM, "ic+dic+f16+df16", "w38", split=base)
    tr, te = sp["train_all"], sp["test"]
    m = HistGradientBoostingRegressor(**dict(BASE, **VARIANTS[variant]), early_stopping=False, random_state=0)
    p = m.fit(tr.x1.astype(np.float64), tr.y1.astype(np.float64)).predict(te.x1.astype(np.float64))
    y = te.y1.astype(np.float64)
    ape = np.abs(p - y) / np.abs(y)
    return setting, variant, dict(MAPE=100 * float(ape.mean()),
                                  per_battery={str(n): [float(ape[te.battery == i].sum()), int((te.battery == i).sum())]
                                               for i, n in enumerate(te.names) if (te.battery == i).any()})


def main():
    from run_ic import CV_SETTINGS, PAIR_SETTINGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    settings = ["all"] + CV_SETTINGS + PAIR_SETTINGS
    jobs = [(s, v) for v in VARIANTS for s in settings]
    res = {v: {} for v in VARIANTS}
    with ProcessPoolExecutor(a.workers) as ex:
        for s, v, r in ex.map(job, jobs):
            res[v][s] = r
    out = {}
    for v in VARIANTS:
        per = {}
        for s in CV_SETTINGS:
            for n, (sa, k) in res[v][s]["per_battery"].items():
                per.setdefault(n, []).append(100 * sa / k)
        out[v] = dict(fixed=res[v]["all"]["MAPE"], cv=float(np.mean([res[v][s]["MAPE"] for s in CV_SETTINGS])),
                      pairs=float(np.mean([res[v][s]["MAPE"] for s in PAIR_SETTINGS])),
                      cv_per_battery={n: float(np.mean(x)) for n, x in per.items()},
                      pairs_per_setting={s: res[v][s]["MAPE"] for s in PAIR_SETTINGS})
        print(f"{v:48s} fixed {out[v]['fixed']:.3f}  CV {out[v]['cv']:.3f}  pairs {out[v]['pairs']:.3f}")
    json.dump(out, open(os.path.join(HERE, "results", "gbr_sensitivity.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
