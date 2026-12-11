#!/usr/bin/env python
"""Which voltage bins of the IC curve SRIC-GBR uses: grouped permutation importance on the test cells.

SRIC input (161 columns, ic_study/registry.py): Q channel (0-31), dQ/dV (32-63), their reference differences (64-95,
96-127), the 16 charge statistics (128-143), their differences (144-159) and t (160).  Groups: each curve channel in
four sub-windows of 8 bins (3.80-3.90, 3.90-4.00, 4.00-4.10 and 4.10-4.20 V; the Q bins of the last sub-window hold
the charge accumulated over the whole window).  For every setting SRIC-GBR is fitted as in paper/gbr_baselines.py;
the columns of a group are permuted jointly across the test rows (same permutation for all columns of the group,
5 repeats) and the increase of the test MAPE (percentage points) is averaged over the repeats and the settings.  Settings: XJTU battery-level CV (12 folds)
and the 15 protocol pairs (leakage-free scaling), TJU battery-level CV (12 folds; ext_study/ext_data.py).

  OMP_NUM_THREADS=2 python paper/subwindow_importance.py -> paper/results/subwindow_importance.json
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
for p in ("src", "ic_study", "ext_study"):
    sys.path.insert(0, os.path.join(ROOT, p))

L = 32
CHANNELS = {"Q": 0, "dQ/dV": L, "dQ": 2 * L, "d(dQ/dV)": 3 * L}
WINDOWS = ["3.80-3.90", "3.90-4.00", "4.00-4.10", "4.10-4.20"]
GROUPS = {f"{c}|{w}": list(range(o + 8 * i, o + 8 * i + 8)) for c, o in CHANNELS.items() for i, w in enumerate(WINDOWS)}
REPEATS = 5


def data(setting):
    if setting.startswith("TJU"):
        import ext_data as D
        sp = D.build_split(setting.split("|", 1)[1], "lf")
        X = D.inputs(sp, "SRIC")
        return X["train_all"][0], sp["train_all"].y1, X["test"][0], sp["test"].y1
    import registry
    from mtlsoh.data import build_split
    base = registry.build_cv_split(setting, "train-stats") if setting.startswith("cv:") else \
        build_split(setting, normalization="train-stats")
    sp = registry.build_input_split(setting, "train-stats", "ic+dic+f16+df16", "w38", split=base)
    return sp["train_all"].x1, sp["train_all"].y1, sp["test"].x1, sp["test"].y1


def job(setting):
    from sklearn.ensemble import HistGradientBoostingRegressor
    xtr, ytr, xte, yte = (np.asarray(a, np.float64) for a in data(setting))
    assert xtr.shape[1] == 4 * L + 33, xtr.shape
    m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=False, random_state=0)
    m.fit(xtr, ytr)
    mape = lambda x: 100 * float(np.mean(np.abs(m.predict(x) - yte) / np.abs(yte)))
    base = mape(xte)
    rng = np.random.default_rng(0)
    out = {}
    for g, cols in GROUPS.items():
        inc = []
        for _ in range(REPEATS):
            xp = xte.copy()
            xp[:, cols] = xte[rng.permutation(len(xte))][:, cols]
            inc.append(mape(xp) - base)
        out[g] = float(np.mean(inc))
    return setting, base, out


def main():
    sys.path.insert(0, os.path.join(ROOT, "ic_study"))
    from run_ic import CV_SETTINGS, PAIR_SETTINGS
    import ext_data as D
    kinds = {"XJTU CV": CV_SETTINGS, "XJTU pairs": PAIR_SETTINGS,
             "TJU CV": [f"TJU|{s}" for s in D.settings("cv")]}
    jobs = [s for v in kinds.values() for s in v]
    res = {}
    with ProcessPoolExecutor(int(os.environ.get("NW", 39))) as ex:
        for setting, base, out in ex.map(job, jobs):
            res[setting] = dict(base=base, inc=out)
    summary = {k: dict(n_settings=len(v), base=float(np.mean([res[s]["base"] for s in v])),
                       importance={g: float(np.mean([res[s]["inc"][g] for s in v])) for g in GROUPS})
               for k, v in kinds.items()}
    json.dump(dict(summary=summary, groups={g: [c[0], c[-1]] for g, c in GROUPS.items()}),
              open(os.path.join(HERE, "results", "subwindow_importance.json"), "w"), indent=1)
    for k, v in summary.items():
        top = sorted(v["importance"].items(), key=lambda kv: -kv[1])[:8]
        print(k, round(v["base"], 3), [(g, round(x, 3)) for g, x in top])


if __name__ == "__main__":
    main()
