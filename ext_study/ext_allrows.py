#!/usr/bin/env python
"""TJU: the models scored on every record of the test cells (the supplementary material; the TJU counterpart of
paper/allrows.py).

The external validation scores the rows that the evaluation keeps: the rows of a test cell that pass the whole-record
3-sigma row filter of PINN4SOH (on the features only under the leakage-free protocol), as the first cycle of a pair.
This script rebuilds every leakage-free TJU setting (ext_data.build_split, same training cells and rows, same causal
reference of the test cells) with each test cell given every CSV row with finite statistics and capacity, refits
SRIC-GBR, the tree on the 17 statistics and the two input variants of Table 4 (SRICq, SRICnoref; added 2026-12-11)
(ext_gbr.py), re-runs the saved networks (PI-MTL, PINN4SOH; the factor of
nets_lr_selection.json, and in the transfer settings also factor 1, 'MODEL@f1', ext_nets.py --phase frozen) on the
same records,
and reports MAPE on the published rows (asserted equal to ext_study/results/gbr_ext.json and to the saved network
predictions), on all records and on the records added.

Summaries (as ext_summary.py, pooled over the three batches): fixed split, mean over the three batches; battery-level
CV, mean over the 130 cells of the per-cell MAPE and the paired per-cell difference to PI-MTL (bootstrap SE stratified
by (batch, condition), cells won); transfer, mean over the 11 leave-one-condition-out settings and the paired
per-setting difference to PI-MTL as selected and at factor 1 (SD / sqrt(11), settings won); for the input variants
of the trees also the paired differences to SRIC-GBR (as Table 4).  Networks: mean over the
seeds of the single-run MAPE.

  OMP_NUM_THREADS=1 .venv/bin/python ext_study/ext_allrows.py [--workers 26] -> ext_study/results/allrows_ext.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

PROT = "lf"
TREES = ["SRIC", "F17", "SRICq", "SRICnoref"]
COLUMNS = {"SRICq": ("SRIC", [31, 95] + list(range(128, 161)))}    # as ext_gbr.py
NETS = ["Ours", "PINN"]
GROUPS = ["TJU-NCA", "TJU-NCM", "TJU-NCMNCA"]


def settings():
    import ext_data as D
    return [s for k in ("fixed", "cv", "transfer") for s in D.settings(k) if s.split(":")[1] in GROUPS]


def factors(net, setting):
    from ext_nets import SELECTION
    sel = json.load(open(SELECTION))[f"{net}|{PROT}|{setting.split(':')[1]}"]["factor"]
    out = {net: sel}
    if setting.startswith("loco:"):
        out[f"{net}@f1"] = 1.0          # the XJTU learning rate (the selected factor itself where that is 1)
    return out


def seed_dirs(net, setting, f):
    """run directories of every seed of `net` at learning-rate factor f in `setting`; an incomplete set of seeds gives
    no summary"""
    from ext_nets import RUNS, SEEDS, slug
    expected = SEEDS[{"fixed": "fixed", "cv": "cv", "loco": "transfer"}[setting.split(":")[0]]]
    rds = sorted(glob.glob(os.path.join(RUNS, net, PROT, slug(setting), f"f{f:g}", "seed*")))
    found = sorted(int(os.path.basename(r)[4:]) for r in rds)
    if found != expected:
        raise RuntimeError(f"{net} {setting} f{f:g}: seeds {found}, expected {expected}; no summary written")
    return [os.path.join(RUNS, net, PROT, slug(setting), f"f{f:g}", f"seed{k}") for k in expected]


def job(setting):
    import pandas as pd
    import torch

    import ext_data as D
    from ext_nets import RUNS, slug
    from mtlsoh import train
    from sklearn.ensemble import HistGradientBoostingRegressor
    torch.set_num_threads(1)

    _, test = D.split_names(setting)
    orig = D.read_filtered
    published = {n: set(orig(n, False)["cycle index"].astype(int).tolist()[:-1]) for n in test}

    def every_finite_row(name, label_filter):
        if name in test:
            df = pd.read_csv(D.BATS[name]["path"])
            df.insert(df.shape[1] - 1, "cycle index", np.arange(df.shape[0]))
            return df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
        return orig(name, label_filter)

    D.read_filtered = every_finite_row
    D._FILT.clear()
    sp = D.build_split(setting, PROT)
    te = sp["test"]
    assert sorted(te.names) == sorted(test), (setting, te.names)
    last = np.r_[np.where(np.diff(te.battery) != 0)[0], len(te.battery) - 1]
    y = np.concatenate([te.y1, te.y2[last]]).astype(np.float64)
    b = np.concatenate([te.battery, te.battery[last]])
    lastrow = {bi: int(every_finite_row(n, False)["cycle index"].values[-1]) for bi, n in enumerate(te.names)}
    c = np.concatenate([te.cycle, [lastrow[int(i)] for i in te.battery[last]]]).astype(int)
    pub = np.array([int(cc) in published[te.names[int(bb)]] for bb, cc in zip(b, c)])
    assert sum(len(v) for v in published.values()) == int(pub.sum()), "published rows not all scored"
    preds = {}
    for spec in TREES:
        src, cols = COLUMNS.get(spec, (spec, None))
        X = D.inputs(sp, src)
        if cols is not None:
            assert X["train_all"][0].shape[1] == 161, X["train_all"][0].shape
            X = {k: tuple(v[:, cols] for v in vv) for k, vv in X.items()}
        x = np.concatenate([X["test"][0], X["test"][1][last]])
        m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=False, random_state=0)
        preds[f"GBR:{spec}"] = [m.fit(X["train_all"][0], sp["train_all"].y1.astype(np.float64)).predict(x)]
    x = np.concatenate([te.x1, te.x2[last]]).astype(np.float32)
    for net in NETS:
        for label, f in factors(net, setting).items():
            P = []
            for rd in seed_dirs(net, setting, f):
                cfg = json.load(open(os.path.join(rd, "result.json")))["config"]
                model = train.build_model(cfg)
                model.load_state_dict(torch.load(os.path.join(rd, "model.pt"), map_location="cpu"))
                model.eval()
                p = train.predict(model, torch.as_tensor(x)).numpy().astype(np.float64)
                d = np.load(os.path.join(rd, "pred.npz"))     # the published rows reproduce the saved prediction
                key = {(str(d["names"][bb]), int(cc)): v for bb, cc, v in zip(d["battery"], d["cycle"], d["y_pred"])}
                mine = p[pub]
                theirs = np.array([key[(te.names[int(b[j])], int(c[j]))] for j in np.where(pub)[0]])
                assert len(key) == len(theirs) and np.allclose(mine, theirs, atol=2e-4, rtol=0), \
                    (label, setting, rd, float(np.abs(mine - theirs).max()))
                P.append(p)
            assert P, (label, setting)
            preds[label] = P
    D.read_filtered = orig
    D._FILT.clear()
    out = {}
    for name, P in preds.items():
        A = [100 * np.abs(p - y) / np.abs(y) for p in P]
        mean = lambda f: float(np.mean([f(a) for a in A]))  # noqa: E731  (over seeds)
        out[name] = dict(published=mean(lambda a: a[pub].mean()), all=mean(lambda a: a.mean()),
                         added=mean(lambda a: a[~pub].mean()) if (~pub).any() else None,
                         n_published=int(pub.sum()), n_all=len(y), n_runs=len(A),
                         per_cell={te.names[i]: [mean(lambda a: a[(b == i) & pub].mean()), mean(lambda a: a[b == i].mean())]
                                   for i in range(len(te.names))})
    return setting, out


def main():
    import ext_data as D
    from ext_summary import boot_se
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=26)
    a = ap.parse_args()
    sets = settings()
    with ProcessPoolExecutor(a.workers) as ex:
        res = dict(ex.map(job, sets))
    ref = json.load(open(os.path.join(HERE, "results", "gbr_ext.json")))[PROT]
    for s in sets:              # the published rows reproduce the trees of the paper exactly
        for t in TREES:
            assert abs(res[s][f"GBR:{t}"]["published"] - ref[s][t]["MAPE"]) < 1e-9, (s, t)
    models = list(dict.fromkeys(m for s in sets for m in res[s]))
    fixed = [s for s in sets if s.startswith("fixed:")]
    cv = [s for s in sets if s.startswith("cv:")]
    tr = [s for s in sets if s.startswith("loco:")]
    summary = {}
    for m in models:
        o = {}
        if m in res[fixed[0]]:
            o["fixed"] = {k: float(np.mean([res[s][m][k] for s in fixed])) for k in ("published", "all", "added")}
            o["fixed"].update(n_published=int(sum(res[s][m]["n_published"] for s in fixed)),
                              n_all=int(sum(res[s][m]["n_all"] for s in fixed)))
        if m in res[cv[0]]:
            cells = {}
            for s in cv:
                cells.update(res[s][m]["per_cell"])
            o["cv"] = dict(cell_published=float(np.mean([v[0] for v in cells.values()])),
                           cell_all=float(np.mean([v[1] for v in cells.values()])), n_cells=len(cells),
                           n_published=int(sum(res[s][m]["n_published"] for s in cv)),
                           n_all=int(sum(res[s][m]["n_all"] for s in cv)))
            o["_cells"] = cells
        o["transfer"] = {k: float(np.mean([res[s][m][k] for s in tr if res[s][m][k] is not None]))
                         for k in ("published", "all")}
        o["_tr"] = {s: (res[s][m]["published"], res[s][m]["all"]) for s in tr}
        summary[m] = o
    for m in models:
        if m.startswith("Ours"):
            continue
        refc = summary["Ours"]["_cells"]
        for j, rows in ((0, "published"), (1, "all")):
            if summary[m].get("_cells"):
                d = {n: v[j] - refc[n][j] for n, v in summary[m]["_cells"].items()}
                summary[m]["cv"][f"vs_Ours_{rows}"] = dict(mean=float(np.mean(list(d.values()))), se=boot_se(d),
                                                           won=int(sum(x < 0 for x in d.values())), n=len(d))
            for ref in ("Ours", "Ours@f1"):      # PI-MTL as selected and at the XJTU learning rate
                dt = np.array([summary[m]["_tr"][s][j] - summary[ref]["_tr"][s][j] for s in tr])
                summary[m]["transfer"][f"vs_{ref}_{rows}"] = dict(mean=float(dt.mean()),
                                                                  se=float(dt.std(ddof=1) / np.sqrt(len(dt))),
                                                                  won=int((dt < 0).sum()), n=len(dt))
    sric = summary["GBR:SRIC"]
    for m in ("GBR:F17", "GBR:SRICq", "GBR:SRICnoref"):      # input variants of the trees minus SRIC-GBR, as Table 4
        for j, rows in ((0, "published"), (1, "all")):
            d = {n: v[j] - sric["_cells"][n][j] for n, v in summary[m]["_cells"].items()}
            summary[m]["cv"][f"vs_GBR:SRIC_{rows}"] = dict(mean=float(np.mean(list(d.values()))), se=boot_se(d),
                                                           won=int(sum(x < 0 for x in d.values())), n=len(d))
            dt = np.array([summary[m]["_tr"][s][j] - sric["_tr"][s][j] for s in tr])
            summary[m]["transfer"][f"vs_GBR:SRIC_{rows}"] = dict(mean=float(dt.mean()),
                                                                 se=float(dt.std(ddof=1) / np.sqrt(len(dt))),
                                                                 won=int((dt < 0).sum()), n=len(dt))
    for m in summary:
        summary[m]["cells"] = summary[m].pop("_cells", None)
        summary[m].pop("_tr")
    added = {s: res[s]["GBR:SRIC"]["n_all"] - res[s]["GBR:SRIC"]["n_published"] for s in sets}
    json.dump(dict(method=__doc__.split("\n\n")[1].strip(), summary=summary, settings=res,
                   rows_added=dict(fixed=sum(added[s] for s in fixed), cv=sum(added[s] for s in cv))),
              open(os.path.join(HERE, "results", "allrows_ext.json"), "w"), indent=1)
    print(json.dumps({m: {k: v for k, v in d.items() if k != "cells"} for m, d in summary.items()}, indent=1))
    _ = D


if __name__ == "__main__":
    main()
