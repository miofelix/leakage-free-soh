#!/usr/bin/env python
"""Tuning-free gradient-boosting references for the paper, on exactly the deep models' samples and inputs.

Inputs: 'F17' = the reproduction's 16 statistics + t; 'SRIC' = the inputs of ICReg-d / ICPINN-d (IC curve 2x32,
its reference difference 2x32, the 16 statistics, their reference differences, t; ic_study/registry.py); 'SRICcv' =
the inputs of ICReg-dh / ICPINN-dh (curve, its reference difference, the 8 CV statistics, t).
Regressor: sklearn HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05) fitted on all training pairs'
first cycles (fit_gbr), one seed.
'SRICstat' = the 16 statistics, their reference differences and t (the inputs of Ours-d; no curve).
'SRICq' = the SRIC input with the curve and its reference difference
replaced by the total charge of the window, Q(4.20 V) - Q(3.80 V), and its reference difference (columns 31 and 95 of
the SRIC input), with the 16 statistics, their differences and t unchanged: does the voltage-resolved curve add to the
charge passed in the window?  (Trees are invariant to the monotone per-column scalings, so the column selection is
the variant itself.)
'SRICnot' = the SRIC input without the cycle index t (columns 0-159); 'kNN_t' = the 25-nearest-neighbour regressor
on t alone (column 16 of F17), in every setting including the CV.
Run-aware cycle-index control: 'kNN_t_run' = the 25-nearest-neighbour regressor on t fitted, for each test cell, on
the training rows of the cell's protocol; where the protocol is absent from training (the 15 pairs), on those of the
protocols with the cell's charge current (4 A: 2C, R2.5, R3, Satellite; 6 A: 3C, RW), and on all training rows if
there are none.  It uses the run information a deployed estimator would know (protocol or charge current) and no
measurement besides the count.
Settings: the fixed split (all + six single-protocol), the 12 battery-level CV folds and the 15 Table 2 pairs, under
the paper's per-battery scaling ('min-max') and the leakage-free one ('train-stats').
Test cells' reference: registry.REF_RULE (causal; environment SRIC_REF_RULE / SRIC_CAUSAL_TEST=0 for the archived
construction); --tag NAME writes gbr_baselines_NAME.json (and raw/gbr_baselines_NAME_pred.json, gbr_dev_NAME.json,
gbr_dpair_NAME.json) instead of the main files, for the comparison of the reference rules.

  OMP_NUM_THREADS=1 python paper/gbr_baselines.py [--only SRICnoref] -> paper/results/gbr_baselines.json
      {norm: {setting: {input: {"MAPE": %, "RMSE": %, "per_battery": {name: [sum APE, n]}}}}}
      and the test predictions (+ battery index, cycle) in paper/results/raw/gbr_baselines_pred.json
  OMP_NUM_THREADS=1 python paper/gbr_baselines.py --dev -> paper/results/gbr_dev.json (the 7 dev settings; dev score
      = mean MAPE over them, the deep models' selection score)
  OMP_NUM_THREADS=1 python paper/gbr_baselines.py --dev-pairs -> paper/results/gbr_dpair.json (the 15 pairs on the dev
      batteries: train on the two protocols' training batteries minus their dev batteries)
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "ic_study"))

NORMS = ["min-max", "train-stats"]
INPUTS = {"F17": None, "SRIC": "ic+dic+f16+df16", "SRICcv": "ic+dic+cv8",
          "SRICnoref": "ic+f16",          # ablation: the SRIC input without the reference differences
          "SRICstat": "f16+df16"}         # ablation: the statistics and their reference differences, no curve
L_IC = 32
COLUMNS = {"SRICq": ("SRIC", [L_IC - 1, 3 * L_IC - 1] + list(range(4 * L_IC, 4 * L_IC + 33))),  # name -> (input, columns)
           "SRICnot": ("SRIC", list(range(4 * L_IC + 32))),     # the SRIC input without the cycle index t
           "kNN_t": ("F17", [16])}                              # 25-NN on the scaled cycle index t alone
RUN = {"kNN_t_run": ("F17", [16])}                                  # run-aware 25-NN on t (see the docstring)
CURRENT = {"2C": 4, "R2.5": 4, "R3": 4, "satellite": 4, "3C": 6, "RW": 6}
NAMES = list(INPUTS) + list(COLUMNS) + list(RUN)
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
SFX = f"_{TAG}" if TAG else ""


def fit_gbr(xtr, ytr, xte, seed=0):
    """the trees: HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05), no early stopping"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=False, random_state=seed)
    return m.fit(xtr, ytr).predict(xte)


def fit_knn(xtr, ytr, xte, seed=0):
    """the 25-nearest-neighbour regressor (kNN_t: on the scaled cycle index alone)"""
    from sklearn.neighbors import KNeighborsRegressor
    return KNeighborsRegressor(n_neighbors=25).fit(xtr, ytr).predict(xte)


def protocol(name: str) -> str:
    return "satellite" if "satellite" in name else name.split("_")[0]


def run_aware_knn(tr, te, col):
    """25-NN on column col per test cell's protocol, else its charge current, else all training rows"""
    ptr = np.array([protocol(str(tr.names[b])) for b in tr.battery])
    pte = np.array([protocol(str(te.names[b])) for b in te.battery])
    p = np.full(len(te.y1), np.nan)
    for g in np.unique(pte):
        m = pte == g
        keep = ptr == g
        if not keep.any():
            keep = np.array([CURRENT[q] == CURRENT[g] for q in ptr])
        if not keep.any():
            keep = np.ones(len(ptr), bool)
        p[m] = fit_knn(tr.x1[keep][:, [col]].astype(np.float64), tr.y1[keep].astype(np.float64),
                       te.x1[m][:, [col]].astype(np.float64), 0)
    return p


def job(args):
    norm, setting, names = args
    import registry
    from mtlsoh.data import build_split
    base = registry.build_cv_split(setting, norm) if setting.startswith("cv:") else build_split(setting, normalization=norm)
    out = {}
    for name in names:
        src, cols = (COLUMNS | RUN).get(name, (name, None))
        inputs = INPUTS[src]
        sp = base if inputs is None else registry.build_input_split(setting, norm, inputs, "w38", split=base)
        tr, te = sp["train_all"], sp["test"]
        if cols is not None:
            assert tr.x1.shape[1] == (4 * L_IC + 33 if src == "SRIC" else 17), tr.x1.shape
        sel = slice(None) if cols is None else cols
        if name in RUN:
            p = run_aware_knn(tr, te, cols[0])
        else:
            p = (fit_knn if name.startswith("kNN") else fit_gbr)(tr.x1[:, sel].astype(np.float64),
                                                                tr.y1.astype(np.float64),
                                                                te.x1[:, sel].astype(np.float64), 0)
        y = te.y1.astype(np.float64)
        ape = np.abs(p - y) / np.abs(y)
        out[name] = dict(MAPE=100 * float(ape.mean()), RMSE=100 * float(np.sqrt(np.mean((p - y) ** 2))),
                         per_battery={n: [float(ape[te.battery == i].sum()), int((te.battery == i).sum())]
                                      for i, n in enumerate(te.names) if (te.battery == i).any()},
                         pred=p.tolist(), battery=te.battery.tolist(), cycle=te.cycle.tolist(),
                         names=[str(n) for n in te.names])
    return norm, setting, out


def dev(pairs=False):
    """the same regressors on the 7 dev settings (model-selection reference) -> paper/results/gbr_dev.json, or on the
    15 cross-protocol pairs evaluated on the dev batteries ('dev:pair:A+B') -> paper/results/gbr_dpair.json"""
    from run_ic import DEV_PAIR_SETTINGS, DEV_SETTINGS
    settings, name = (DEV_PAIR_SETTINGS, "gbr_dpair") if pairs else (DEV_SETTINGS, "gbr_dev")
    name += SFX
    res, raw = {n: {} for n in NORMS}, {n: {} for n in NORMS}
    with ProcessPoolExecutor(int(os.environ.get("NW", 24))) as ex:
        for norm, setting, out in ex.map(job, [(n, s, NAMES) for n in NORMS for s in settings]):
            raw[norm][setting] = out
            res[norm][setting] = {k: {kk: vv for kk, vv in v.items() if kk not in ("pred", "battery", "cycle", "names")}
                                  for k, v in out.items()}
    json.dump(res, open(os.path.join(HERE, "results", f"{name}.json"), "w"), indent=0)
    os.makedirs(os.path.join(HERE, "results", "raw"), exist_ok=True)
    json.dump(raw, open(os.path.join(HERE, "results", "raw", f"{name}_pred.json"), "w"))       # not committed
    for n in NORMS:
        print(n, {k: round(float(np.mean([res[n][s][k]["MAPE"] for s in settings])), 3) for k in NAMES})


def main():
    sys.path.insert(0, os.path.join(ROOT, "ic_study"))
    if "--dev" in sys.argv or "--dev-pairs" in sys.argv:
        return dev(pairs="--dev-pairs" in sys.argv)
    from run_ic import CV_SETTINGS, PAIR_SETTINGS, TEST_SETTINGS
    # --only NAME[,NAME]: fit only these inputs and merge them into the existing result files (the fits are
    # deterministic, so the other inputs' entries are unchanged)
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    names = only or NAMES
    jobs = [(n, s, names) for n in NORMS for s in TEST_SETTINGS + CV_SETTINGS + PAIR_SETTINGS]
    raw_path = os.path.join(HERE, "results", "raw", f"gbr_baselines{SFX}_pred.json")
    res = json.load(open(raw_path)) if only else {n: {} for n in NORMS}
    with ProcessPoolExecutor(int(os.environ.get("NW", 24))) as ex:
        for norm, setting, out in ex.map(job, jobs):
            res.setdefault(norm, {}).setdefault(setting, {}).update(out)
    os.makedirs(os.path.join(HERE, "results", "raw"), exist_ok=True)
    json.dump(res, open(raw_path, "w"))                                                       # not committed
    json.dump({n: {s: {k: {kk: vv for kk, vv in v.items() if kk not in ("pred", "battery", "cycle", "names")}
                       for k, v in d.items()} for s, d in r.items()} for n, r in res.items()},
              open(os.path.join(HERE, "results", f"gbr_baselines{SFX}.json"), "w"), indent=0)
    for n in NORMS:
        t3 = {k: res[n]["all"][k]["MAPE"] for k in names}
        t1 = {k: np.mean([res[n][s][k]["MAPE"] for s in TEST_SETTINGS[1:]]) for k in names}
        cv = {k: np.mean([res[n][s][k]["MAPE"] for s in CV_SETTINGS]) for k in names}
        t2 = {k: np.mean([res[n][s][k]["MAPE"] for s in PAIR_SETTINGS]) for k in names}
        print(n, "Table3", t3, "Table1", t1, "CV", cv, "Table2", t2)


if __name__ == "__main__":
    main()
