#!/usr/bin/env python
"""The trees scored on every record of the test cells (the supplementary material).

The paper scores the rows that the evaluation keeps: the rows of a test cell that pass the whole-record 3-sigma row
filter of PINN4SOH (applied to the features only under the leakage-free protocol), as the first cycle of a pair (so
the last kept row is not scored).  This script refits the trees exactly as paper/gbr_baselines.py (same training
rows, inputs, causal reference of the test cells, settings) and scores them on every record of the test cells with
finite statistics and label, so that no test row is selected with information from the cell's whole record.

Settings: the all-dataset fixed split, the 12 battery-level CV folds and the 15 cross-protocol pairs, leakage-free
protocol; SRIC-GBR (full SRIC input), the trees on the 17 statistics of PINN4SOH and the two input variants of
Table 4 that test the curve and the reference differences (SRICq: window charge and its reference difference for the
curve; SRICnoref: without reference differences; added 2026-12-11), and the saved runs of PI-MTL and PINN4SOH (checkpoints of the fixed split, runs/table3_lf,
of the CV, ic_study/runs/iccv_lf, and of the pairs, ic_study/runs/icpair_lf; their inputs need no reference) re-run
on the same records.  Reported per setting: MAPE on the published rows (must equal paper/results/gbr_baselines.json and
the saved network predictions), on all finite records and on the records added; for the CV also the per-cell mean
and the paired per-cell difference to PI-MTL (as the paper: mean over the cells, protocol-stratified bootstrap SE,
cells won); for the pairs the mean over the 15 pairs and the paired per-pair difference to PI-MTL (leave-one-protocol-
out jackknife SE, pairs won); for the input variants of the trees also the paired differences to SRIC-GBR (as
Table 4).  Networks: mean over the seeds of the single-run MAPE.

  OMP_NUM_THREADS=1 python paper/allrows.py [--workers 13] -> paper/results/allrows.json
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
sys.path.insert(0, HERE)
from mtlsoh.data import BATCHES  # noqa: E402

NORM = "train-stats"
MODELS = {"SRIC": "ic+dic+f16+df16", "F17": None,     # as paper/gbr_baselines.py INPUTS and COLUMNS
          "SRICq": "ic+dic+f16+df16", "SRICnoref": "ic+f16"}
COLUMNS = {"SRICq": [31, 95] + list(range(128, 161))}  # window charge, its reference difference, statistics and t
NETS = ["Ours", "PINN"]                                 # PI-MTL and PINN4SOH (17 statistics; no reference)


def net_runs(net, setting):
    """[(config, checkpoint, saved pred.npz)] of the paper's runs of `net` in `setting`"""
    import glob
    if setting == "all":
        cfgs = sorted(glob.glob(os.path.join(ROOT, "results", "raw", "table3_lf", net, "all", "seed*.json")))
        dirs = [os.path.join(ROOT, "runs", "table3_lf", net, "all", os.path.basename(c)[:-5]) for c in cfgs]
    else:
        exp = "iccv_lf" if setting.startswith("cv:") else "icpair_lf"
        sub = setting.replace(":", "_").replace("+", "-plus-")
        # the dev-selected configuration only (ic_study/run_ic.py runs it under this tag), never seeds of another one
        tag = json.load(open(os.path.join(ROOT, "results", "selected_configs_lf.json")))[net]["tag"]
        cfgs = sorted(glob.glob(os.path.join(ROOT, "ic_study", "raw", exp, f"{net}@{tag}", sub, "seed*.json")))
        dirs = [c.replace(os.path.join("ic_study", "raw"), os.path.join("ic_study", "runs"))[:-5] for c in cfgs]
    expected = list(range(10)) if setting == "all" else [0, 1, 2]       # seeds of the article's runs
    found = sorted(int(os.path.basename(c)[4:-5]) for c in cfgs)
    if found != expected:   # an incomplete reproduction gives no summary
        raise RuntimeError(f"{net} {setting}: seeds {found}, expected {expected}; no summary written")
    return [(json.load(open(c))["config"], os.path.join(d, "model.pt"), os.path.join(d, "pred.npz"))
            for c, d in zip(cfgs, dirs)]
SETTINGS = (["all"] + [f"cv:{r}:{f}" for r in range(3) for f in range(4)]
            + [f"pair:{a}+{b}" for i, a in enumerate(BATCHES) for b in BATCHES[i + 1:]])


def fit_gbr(xtr, ytr, xte, seed=0):
    """the trees: HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05), no early stopping"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=False, random_state=seed)
    return m.fit(xtr, ytr).predict(xte)


def job(setting):
    import pandas as pd

    import icdata
    import mtlsoh.data as D
    import registry

    paths = {b["name"]: b["path"] for b in D.list_batteries()}
    if setting == "all":
        test = [b["name"] for b in D.list_batteries() if b["is_test"]]
    elif setting.startswith("pair:"):
        st = D.parse_setting(setting)
        test = [b["name"] for b in D.list_batteries() if b["is_test"] and b["batch"] in st.test_batches]
    else:
        _, rep, fold = setting.split(":")
        test = registry.cv_folds()[(int(rep), int(fold))][1]
    test_paths = {os.path.abspath(paths[n]) for n in test}
    orig = D._read_filtered
    # the published rows of each test cell: the rows the filter keeps, without the last (it is only a pair's x2)
    published = {n: set(orig(paths[n], label_filter=False)["cycle index"].astype(int).tolist()[:-1]) for n in test}

    def every_finite_row(path, label_filter=True):
        if os.path.abspath(path) in test_paths:
            df = pd.read_csv(path)
            df.insert(df.shape[1] - 1, "cycle index", np.arange(df.shape[0]))
            return df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
        return orig(path, label_filter)

    D._read_filtered = icdata._read_filtered = every_finite_row
    icdata._FILT.clear()
    base = registry.build_cv_split(setting, NORM) if setting.startswith("cv:") else D.build_split(setting,
                                                                                                    normalization=NORM)
    out = {}
    import torch
    from mtlsoh import train
    torch.set_num_threads(1)
    for name in list(MODELS) + NETS:
        inputs = MODELS.get(name)
        sp = base if inputs is None else registry.build_input_split(setting, NORM, inputs, "w38", split=base)
        tr, te = sp["train_all"], sp["test"]
        assert sorted(te.names) == sorted(test), (setting, te.names)
        # every row of a test cell: the x1 of its pairs and the x2 of its last pair
        last = np.r_[np.where(np.diff(te.battery) != 0)[0], len(te.battery) - 1]
        x = np.concatenate([te.x1, te.x2[last]]).astype(np.float64)
        y = np.concatenate([te.y1, te.y2[last]]).astype(np.float64)
        b = np.concatenate([te.battery, te.battery[last]])
        nxt = {}
        for bi, n in enumerate(te.names):
            rows = icdata.filtered_rows(n, NORM)
            nxt[bi] = int(rows[-1])
        c = np.concatenate([te.cycle, [nxt[int(i)] for i in te.battery[last]]]).astype(int)
        pub = np.array([int(cc) in published[te.names[int(bb)]] for bb, cc in zip(b, c)])
        assert sum(len(v) for v in published.values()) == int(pub.sum()), "published rows not all scored"
        if name in MODELS:
            cols = COLUMNS.get(name, slice(None))
            assert name not in COLUMNS or x.shape[1] == 161, x.shape
            P = [fit_gbr(tr.x1.astype(np.float64)[:, cols], tr.y1.astype(np.float64), x[:, cols], 0)]
        else:
            P = []
            for cfg, ckpt, saved in net_runs(name, setting):
                net = train.build_model(cfg)
                net.load_state_dict(torch.load(ckpt, map_location="cpu"))
                net.eval()
                p = train.predict(net, torch.as_tensor(x, dtype=torch.float32)).numpy().astype(np.float64)
                d = np.load(saved)       # the published rows reproduce the saved prediction
                key = {(str(d["names"][bb]), int(cc)): v for bb, cc, v in zip(d["battery"], d["cycle"], d["y_pred"])}
                mine = np.array([p[j] for j in range(len(p)) if pub[j]])
                theirs = np.array([key[(te.names[int(b[j])], int(c[j]))] for j in range(len(p)) if pub[j]])
                assert len(key) == len(theirs) and np.allclose(mine, theirs, atol=2e-4, rtol=0), \
                    (name, setting, ckpt, float(np.abs(mine - theirs).max()))
                P.append(p)
        A = [100 * np.abs(p - y) / np.abs(y) for p in P]
        mean = lambda f: float(np.mean([f(a) for a in A]))  # noqa: E731  (over seeds)
        out[name] = dict(published=mean(lambda a: a[pub].mean()), all=mean(lambda a: a.mean()),
                         added=mean(lambda a: a[~pub].mean()), n_published=int(pub.sum()), n_all=len(y), n_runs=len(A),
                         per_cell={te.names[i]: [mean(lambda a: a[(b == i) & pub].mean()), mean(lambda a: a[b == i].mean())]
                                   for i in range(len(te.names))},
                         per_cell_n={te.names[i]: [int(((b == i) & pub).sum()), int((b == i).sum())]
                                     for i in range(len(te.names))})
    D._read_filtered = icdata._read_filtered = orig
    return setting, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=13)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        res = dict(ex.map(job, SETTINGS))
    ref = json.load(open(os.path.join(HERE, "results", "gbr_baselines.json")))[NORM]
    from make_tables import paired_cv, paired_pair
    pairs = [s for s in SETTINGS if s.startswith("pair:")]
    summary = {}
    for m in list(MODELS) + NETS:
        for s in SETTINGS:      # the published rows reproduce the paper's trees exactly
            if m in MODELS:
                assert abs(res[s][m]["published"] - ref[s][m]["MAPE"]) < 1e-9, (s, m, res[s][m]["published"],
                                                                                ref[s][m]["MAPE"])
        cv = [s for s in SETTINGS if s.startswith("cv:")]
        cells = {}
        for s in cv:
            for n, v in res[s][m]["per_cell"].items():
                cells.setdefault(n, []).append(v)
        summary[m] = dict(
            fixed={k: res["all"][m][k] for k in ("published", "all", "added", "n_published", "n_all")},
            cv=dict(published=float(np.mean([res[s][m]["published"] for s in cv])),
                    all=float(np.mean([res[s][m]["all"] for s in cv])),
                    added=float(np.mean([res[s][m]["added"] for s in cv])),
                    cell_published=float(np.mean([np.mean([v[0] for v in c]) for c in cells.values()])),
                    cell_all=float(np.mean([np.mean([v[1] for v in c]) for c in cells.values()])),
                    n_published=int(np.sum([res[s][m]["n_published"] for s in cv[:4]])),
                    n_all=int(np.sum([res[s][m]["n_all"] for s in cv[:4]]))))
        summary[m]["_cells"] = {n: [float(np.mean([v[0] for v in c])), float(np.mean([v[1] for v in c]))]
                                for n, c in cells.items()}
        summary[m]["pairs"] = dict(published=float(np.mean([res[s][m]["published"] for s in pairs])),
                                   all=float(np.mean([res[s][m]["all"] for s in pairs])),
                                   added=float(np.mean([res[s][m]["added"] for s in pairs])))
        summary[m]["_pb"] = [{s: {n: (res[s][m]["per_cell"][n][j], res[s][m]["per_cell_n"][n][j])
                                  for n in res[s][m]["per_cell"]} for s in pairs} for j in (0, 1)]
    for m in list(MODELS) + NETS:
        if m != "Ours":
            for j, rows in ((0, "published"), (1, "all")):
                summary[m]["cv"][f"vs_Ours_{rows}"] = paired_cv({n: v[j] for n, v in summary[m]["_cells"].items()},
                                                                {n: v[j] for n, v in summary["Ours"]["_cells"].items()})
                summary[m]["pairs"][f"vs_Ours_{rows}"] = paired_pair(summary[m]["_pb"][j], summary["Ours"]["_pb"][j])
    for m in ("F17", "SRICq", "SRICnoref"):     # input variants of the trees minus SRIC-GBR, as Table 4
        for j, rows in ((0, "published"), (1, "all")):
            summary[m]["cv"][f"vs_SRIC_{rows}"] = paired_cv({n: v[j] for n, v in summary[m]["_cells"].items()},
                                                            {n: v[j] for n, v in summary["SRIC"]["_cells"].items()})
            summary[m]["pairs"][f"vs_SRIC_{rows}"] = paired_pair(summary[m]["_pb"][j], summary["SRIC"]["_pb"][j])
    for m in summary:
        summary[m]["cells"] = summary[m].pop("_cells")
        summary[m].pop("_pb")
    json.dump(dict(summary=summary, settings=res), open(os.path.join(HERE, "results", "allrows.json"), "w"), indent=1)
    print(json.dumps({m: {k: v for k, v in d.items() if k != "cells"} for m, d in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
