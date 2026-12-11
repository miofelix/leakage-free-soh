#!/usr/bin/env python
"""Uncertainty scores within cells, and the degeneracy of PI-MTL's DAGMM mixture.

1. Within-cell ranking (battery-level CV, 12 folds): the paper's Spearman correlations are computed over all rows of a
   setting, i.e. they include the differences between cells.  Here the correlation of a score with the absolute error
   is computed within each test cell of a fold, averaged over the cell's three repetitions and then over the 55 cells,
   for the trees' disagreement score (|SRIC-GBR - seed ensemble of SRIC-PINN (reduced)|, against the trees' error; as
   paper/uq_trees.py) and for PI-MTL's DAGMM energy (mean over its seeds) and seed spread (against the error of its
   seed ensemble; as ic_study/summarize_ic.py).  Also: the number of cells with a negative mean correlation.
2. DAGMM mixture of PI-MTL (leakage-free runs: fixed split 10, CV 36, pairs 45, from the diagnostics stored with each
   run (fixed split: results/raw/table3_lf; CV and pairs: ic_study/raw/iccv_lf, icpair_lf), src/mtlsoh/mtl.py
   dagmm_diagnostics on the training rows): n_distinct = exp(H(mean gamma) - mean H(gamma_i)),
   the effective number of components that the memberships tell apart (1 = every sample has the same memberships, the
   mixture acts as one Gaussian), and n_eff = exp(H(phi)), the perplexity of the weights alone.

  python paper/uq_cells.py -> paper/results/uq_cells.json
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import uq_trees as U  # noqa: E402

PROTS = {"lf": "train-stats", "pp": "min-max"}


def rho(s, e):
    if len(e) < 3 or np.all(s == s[0]) or np.all(e == e[0]):
        return np.nan
    return float(spearmanr(s, e).correlation)


def ours_runs(exp, setting):
    d = glob.glob(os.path.join(ROOT, "ic_study", "runs", exp, "Ours@*", U.slug(setting)))
    assert len(d) == 1, (exp, setting, d)
    D = [np.load(f) for f in sorted(glob.glob(os.path.join(d[0], "seed*", "pred.npz")))]
    names = [str(n) for n in D[0]["names"]]
    keys = [(names[b], int(c)) for b, c in zip(D[0]["battery"], D[0]["cycle"])]
    P = np.stack([x["y_pred"].astype(np.float64) for x in D])
    E = np.stack([x["energy_test"].astype(np.float64) for x in D])
    return keys, D[0]["y_true"].astype(np.float64), P, E


def within_cells(prot):
    sfx = U.SFX[prot]
    gt = json.load(open(os.path.join(HERE, "results", "raw", "gbr_baselines_pred.json")))[PROTS[prot]]
    per = defaultdict(lambda: defaultdict(list))
    for s in U.CV_SETTINGS:
        keys, y, P = U.net_runs(f"iccv{sfx}", s)
        pg = U.gbr_pred(gt, s, keys)
        dis, err = np.abs(pg - P.mean(0)), np.abs(pg - y)
        cell = np.array([k[0] for k in keys])
        for n in np.unique(cell):
            m = cell == n
            per["SRIC-GBR: disagreement"][n].append(rho(dis[m], err[m]))
        ko, yo, Po, Eo = ours_runs(f"iccv{sfx}", s)
        ens = Po.mean(0)
        eo, sp, en = np.abs(ens - yo), Po.std(0), Eo.mean(0)
        cello = np.array([k[0] for k in ko])
        for n in np.unique(cello):
            m = cello == n
            per["PI-MTL: energy"][n].append(rho(en[m], eo[m]))
            per["PI-MTL: seed spread"][n].append(rho(sp[m], eo[m]))
    out = {}
    for k, cells in per.items():
        v = np.array([np.nanmean(x) for x in cells.values()])
        out[k] = dict(mean=float(np.nanmean(v)), n_cells=int(np.isfinite(v).sum()), n_negative=int((v < 0).sum()))
    return out


def dagmm():
    out = {}
    srcs = (("fixed split", os.path.join(ROOT, "results", "raw", "table3_lf", "Ours", "all", "seed*.json")),
            ("battery-level CV", os.path.join(ROOT, "ic_study", "raw", "iccv_lf", "Ours@*", "*", "seed*.json")),
            ("pairs", os.path.join(ROOT, "ic_study", "raw", "icpair_lf", "Ours@*", "*", "seed*.json")))
    for label, pattern in srcs:
        fs = sorted(glob.glob(pattern))
        d = [json.load(open(f))["dagmm"]["train"] for f in fs]
        nd = np.array([x["n_distinct"] for x in d])
        ne = np.array([x["n_eff"] for x in d])
        out[label] = dict(n_runs=len(d), n_distinct_below_1_1=int((nd < 1.1).sum()), n_distinct_median=float(np.median(nd)),
                          n_distinct_max=float(nd.max()), n_eff_at_least_2=int((ne >= 2).sum()),
                          n_eff_below_1_1=int((ne < 1.1).sum()))
    return out


def main():
    res = dict(method=__doc__.split("\n\n")[1].strip(), within_cells={p: within_cells(p) for p in PROTS}, dagmm=dagmm())
    json.dump(res, open(os.path.join(HERE, "results", "uq_cells.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "method"}, indent=1))


if __name__ == "__main__":
    main()
