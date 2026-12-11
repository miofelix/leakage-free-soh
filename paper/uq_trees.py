#!/usr/bin/env python
"""Uncertainty score for the proposed estimator (paper, Section 'Uncertainty').

The gradient-boosted trees give one deterministic prediction per row and no uncertainty of their own.  As a score we
use the disagreement between the trees and an independently trained network on the same rows,
    u = | GBR(SRIC) - mean over seeds of SRIC-PINN (reduced) |,
the first-round network (Section 'Model selection'), whose runs exist for every setting of both protocols.  The
alternative is the network's seed spread (standard deviation over its seeds) used as a score for the trees' error.
Both are evaluated, as in ic_study/summarize_ic.py, by the Spearman correlation with the absolute error of the trees
and by the relative risk at 80 % coverage (mean absolute error of the 80 % least uncertain rows / that of all rows;
1 = uninformative), per setting, then averaged over the settings.

This score was added after the first-round test results of the estimators had been seen (the trees were then
selected in the second round); it was first evaluated on the dev batteries only (--part dev: the 7 in-distribution dev
settings and the 15 dev pairs), and only then on the test batteries (--part test: fixed split, battery-level CV and
the 15 pairs).  It is reported as such.

  python paper/uq_trees.py --part dev|test [--prot lf pp]  -> paper/results/uq_trees_<part>.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "ic_study"))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "ic_study"))
import causal_ref  # noqa: E402  (test cells' causal reference: ic_study/causal_infer.py)
from run_ic import CV_SETTINGS, DEV_PAIR_SETTINGS, DEV_SETTINGS, PAIR_SETTINGS, slug  # noqa: E402

NORM = {"lf": "train-stats", "pp": "min-max"}
SFX = {"lf": "_lf", "pp": ""}
NET, INP = "ICPINN-dh", "SRIC"


def rel_risk(score, err, cover=0.8):
    order = np.argsort(score, kind="stable")
    return float(err[order[:int(round(cover * len(err)))]].mean() / err.mean())


def net_runs(exp, setting):
    """(keys, y, P [seeds, n]) of the network in one setting, or None"""
    d = glob.glob(os.path.join(ROOT, "ic_study", "runs", exp, f"{NET}@*", slug(setting)))
    if len(d) != 1:
        return None
    files = sorted(glob.glob(os.path.join(d[0], "seed*", causal_ref.pred_name(NET))))
    if not files:
        return None
    D = [np.load(f) for f in files]
    keys = [(str(D[0]["names"][b]), int(c)) for b, c in zip(D[0]["battery"], D[0]["cycle"])]
    return keys, D[0]["y_true"].astype(np.float64), np.stack([x["y_pred"].astype(np.float64) for x in D])


def gbr_pred(g, setting, keys):
    gg = g[setting][INP]
    gm = {(gg["names"][b], int(c)): p for b, c, p in zip(gg["battery"], gg["cycle"], gg["pred"])}
    return np.array([gm[k] for k in keys])


def evaluate(groups):
    """groups: [(label, exp, settings, gbr dict)] -> {label: {score: (Spearman, rel. risk), n_settings, MAPE}}"""
    out = {}
    for label, exp, settings, g in groups:
        acc = {"disagreement": [], "net_spread": [], "net_own_spread": []}
        mapes = []
        for s in settings:
            r = net_runs(exp, s)
            if r is None:
                print(f"  {exp} {s}: network runs missing")
                break
            keys, y, P = r
            pg = gbr_pred(g, s, keys)
            err = np.abs(pg - y)
            ens = P.mean(0)
            dis, spread = np.abs(pg - ens), P.std(0)
            acc["disagreement"].append((spearmanr(dis, err).correlation, rel_risk(dis, err)))
            acc["net_spread"].append((spearmanr(spread, err).correlation, rel_risk(spread, err)))
            e_net = np.abs(ens - y)                                   # reference: the network's own spread
            acc["net_own_spread"].append((spearmanr(spread, e_net).correlation, rel_risk(spread, e_net)))
            mapes.append(100 * float(np.mean(err / y)))
        else:
            out[label] = {k: tuple(float(x) for x in np.mean(v, 0)) for k, v in acc.items()}
            out[label].update(n_settings=len(settings), gbr_MAPE=float(np.mean(mapes)))
            print(f"{label:22s} " + "  ".join(f"{k} rho {v[0]:.2f} rr {v[1]:.2f}" for k, v in out[label].items()
                                               if isinstance(v, tuple)) + f"  (GBR MAPE {out[label]['gbr_MAPE']:.2f})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["dev", "test"], required=True)
    ap.add_argument("--prot", nargs="+", default=["lf", "pp"])
    a = ap.parse_args()
    res = {}
    for prot in a.prot:
        n, x = NORM[prot], SFX[prot]
        if a.part == "dev":
            gdev = json.load(open(os.path.join(HERE, "results", "raw", "gbr_dev_pred.json")))[n]
            gpair = json.load(open(os.path.join(HERE, "results", "raw", "gbr_dpair_pred.json")))[n]
            groups = [(f"{prot} dev in-distr.", f"icpdev{x}", DEV_SETTINGS, gdev),
                      (f"{prot} dev pairs", f"icdpair{x}", DEV_PAIR_SETTINGS, gpair)]
        else:
            gt = json.load(open(os.path.join(HERE, "results", "raw", "gbr_baselines_pred.json")))[n]
            groups = [(f"{prot} fixed split", f"ictest{x}", ["all"], gt),
                      (f"{prot} battery CV", f"iccv{x}", CV_SETTINGS, gt),
                      (f"{prot} pairs", f"icpair{x}", PAIR_SETTINGS, gt)]
        res[prot] = evaluate(groups)
    json.dump(res, open(os.path.join(HERE, "results", f"uq_trees_{a.part}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
