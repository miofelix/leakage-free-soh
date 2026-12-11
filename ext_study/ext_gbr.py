#!/usr/bin/env python
"""Gradient-boosted trees on the external datasets (SRIC-GBR and its references; ext_study/PROTOCOL.md).

HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=False, random_state=0), the settings of
SRIC-GBR on XJTU, fitted once per (protocol, setting, input) on the first cycles of the training pairs and evaluated
on the first cycles of the test pairs (as paper/gbr_baselines.py).  Inputs: F17, SRIC, SRICnoref, SRICstat and the
variant and comparators below.

'SRICq': the SRIC input with the curve and its reference difference
replaced by the window charge Q(4.20 V) - Q(3.80 V) and its reference difference (columns 31 and 95), statistics,
their differences and t unchanged (as paper/gbr_baselines.py).
Cycle-index controls: 'kNN_t' = the 25-NN regressor on t alone (column 16 of F17), fitted on the batch's training
cells like every input here; 'kNN_t_run' = the same fitted, for each test cell, on the training cells of its
condition; in the transfer settings, where the condition is absent from training, on those with its charge rate, and
on all training cells if there are none (paper/gbr_baselines.py, 'kNN_t_run').
--only NAME[,NAME] fits only these inputs and merges them into the existing result files.
Test cells' reference: causal (ext_data / ic_study/causal_ref.py).

  OMP_NUM_THREADS=1 python ext_study/ext_gbr.py [--kinds fixed cv transfer] [--tag T] -> ext_study/results/gbr_ext{_T}.json
      {prot: {setting: {input: {"MAPE", "RMSE", "per_battery": {name: [sum APE, n]}}}}}
      and the predictions in ext_study/raw/gbr_ext_pred.json (not tracked)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PROTS = ["lf"]      # the leakage-free evaluation of the article (ext_data.py also implements "pp")


COLUMNS = {"SRICq": ("SRIC", [31, 95] + list(range(128, 161))),      # name -> (input, columns), as gbr_baselines.py
           "SRICnot": ("SRIC", list(range(160))),                    # the SRIC input without the cycle index t
           "kNN_t": ("F17", [16])}                                    # 25-NN on the scaled cycle index t alone
RUN = {"kNN_t_run": ("F17", [16])}                                    # condition-aware 25-NN on t (see the docstring)


def charge_rate(cond: str) -> str:
    """'CY25-05_1' -> '05' (temperature, charge rate, discharge rate in the TJU condition names)"""
    return cond.split("-")[1].split("_")[0]


def run_aware_knn(sp, X, y_tr):
    import ext_data as D
    from sklearn.neighbors import KNeighborsRegressor
    tr, te = sp["train_all"], sp["test"]
    ctr = np.array([D.BATS[str(tr.names[b])]["cond"] for b in tr.battery])
    cte = np.array([D.BATS[str(te.names[b])]["cond"] for b in te.battery])
    p = np.full(len(te.y1), np.nan)
    for c in np.unique(cte):
        m = cte == c
        keep = ctr == c
        if not keep.any():
            keep = np.array([charge_rate(q) == charge_rate(c) for q in ctr])
        if not keep.any():
            keep = np.ones(len(ctr), bool)
        p[m] = KNeighborsRegressor(n_neighbors=25).fit(X["train_all"][0][keep], y_tr[keep]).predict(X["test"][0][m])
    return p


def specs_for(setting: str) -> list:
    return ["F17", "SRIC", "SRICnoref", "SRICstat"] + list(COLUMNS) + list(RUN)


def job(args):
    prot, setting, only = args
    import ext_data as D
    from sklearn.ensemble import HistGradientBoostingRegressor
    sp = D.build_split(setting, prot)
    y = sp["test"].y1.astype(np.float64)
    out = {}
    for spec in specs_for(setting):
        if only and spec not in only:
            continue
        src, cols = (COLUMNS | RUN).get(spec, (spec, None))
        X = D.inputs(sp, src)
        if cols is not None:
            assert X["train_all"][0].shape[1] == (161 if src == "SRIC" else 17), X["train_all"][0].shape
            X = {k: tuple(v[:, cols] for v in vv) for k, vv in X.items()}
        if spec.startswith("kNN"):
            from sklearn.neighbors import KNeighborsRegressor
            m = KNeighborsRegressor(n_neighbors=25)
        else:
            m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=False, random_state=0)
        if spec in RUN:
            p = run_aware_knn(sp, X, sp["train_all"].y1.astype(np.float64))
        else:
            p = m.fit(X["train_all"][0], sp["train_all"].y1.astype(np.float64)).predict(X["test"][0])
        ape = np.abs(p - y) / np.abs(y)
        te = sp["test"]
        out[spec] = dict(MAPE=100 * float(ape.mean()), RMSE=100 * float(np.sqrt(np.mean((p - y) ** 2))),
                         per_battery={n: [float(ape[te.battery == i].sum()), int((te.battery == i).sum())]
                                      for i, n in enumerate(te.names) if (te.battery == i).any()},
                         pred=p.tolist(), battery=te.battery.tolist(), cycle=te.cycle.tolist(), names=list(te.names))
    return prot, setting, out


def main():
    import ext_data as D
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=["fixed", "cv", "transfer"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--only", default="", help="NAME[,NAME]: fit only these inputs (lf, TJU) and merge them")
    a = ap.parse_args()
    only = a.only.split(",") if a.only else None
    tag = ("" if a.kinds == ["fixed", "cv", "transfer"] else "_" + "_".join(a.kinds)) + (f"_{a.tag}" if a.tag else "")
    raw_path = os.path.join(HERE, "raw", f"gbr_ext_pred{tag}.json")
    jobs = [(p, s, only) for p in PROTS for k in a.kinds for s in D.settings(k)
            if not only or p == "lf"]
    res = json.load(open(raw_path)) if only else {p: {} for p in PROTS}
    with ProcessPoolExecutor(int(os.environ.get("NW", 24))) as ex:
        for prot, setting, out in ex.map(job, jobs):
            res[prot].setdefault(setting, {}).update(out)
            print(prot, setting, {k: round(v["MAPE"], 3) for k, v in out.items()}, flush=True)
    os.makedirs(os.path.join(HERE, "raw"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(res, open(raw_path, "w"))
    json.dump({p: {s: {k: {kk: vv for kk, vv in v.items() if kk not in ("pred", "battery", "cycle", "names")}
                       for k, v in d.items()} for s, d in r.items()} for p, r in res.items()},
              open(os.path.join(HERE, "results", f"gbr_ext{tag}.json"), "w"), indent=0)


if __name__ == "__main__":
    main()
