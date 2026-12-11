#!/usr/bin/env python
"""A cell whose reference cycles were charged at another current (the supplementary material, 'A reference charged at another
current').

XJTU cell RW_battery-1 charges its first feature rows at 2 A and the rest of its life at 6 A (the charge current of
each feature row is the maximum current of the matched raw charge stage, ic_study/xjtu_raw.py). The whole-record
3-sigma filter removed these rows, so the earlier (non-causal) reference never contained them; the causal reference
(running filter, ic_study/causal_ref.py) keeps them until the filter has seen enough 6 A cycles. This script records

  * the cells with feature rows charged more than 0.5 A away from the cell's median charge current;
  * the scored rows of RW_battery-1 (leakage-free CV) and how many of them have a 2 A cycle in their causal reference;
  * the CV MAPE (%) on this cell of every model with reference differences, with the causal and with the earlier
    reference (the earlier summary: ic_study/results/summary_iccv_lf_archived.json, written by
    ic_study/summarize_ic.py --archived --exps iccv_lf), and of SRIC-GBR;
  * for the full-input networks, the MAPE on the rows whose reference contains a 2 A cycle and on the other rows;
  * the per-cell CV mean over the 55 cells and over the 54 others;
  * the cell's finite feature records outside the scored rows and the CV MAPE of SRIC-GBR and PI-MTL on all
    finite records and on these added ones (from the per-cell MAPE of paper/results/allrows.json on the scored
    rows and on all finite records, per repetition).

  python paper/rw1_case.py -> paper/results/rw1_case.json
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "ic_study"))
import causal_ref  # noqa: E402
import registry  # noqa: E402
import xjtu_raw  # noqa: E402

CELL = "RW_battery-1"
WINDOW = "w38"
NETS = ["ICPINN-d", "ICReg-d", "ICPINN-dh", "ICReg-dh", "Ours-d", "Ours"]


def charge_currents():
    z = np.load(xjtu_raw.OUT)
    names = sorted({k.split("|")[0] for k in z.files})
    odd = {}
    for n in names:
        im = z[f"{n}|charge_imax"]
        med = float(np.median(im))
        idx = np.where(np.abs(im - med) > 0.5)[0]
        if len(idx):
            odd[n] = dict(median_A=med, rows=idx.tolist(), current_A=[round(float(v), 2) for v in im[idx]])
    return odd


def cv_rows(gbr):
    """{repetition: scored cycles of CELL} in the leakage-free CV (GBR prediction cache)"""
    out = {}
    for s, v in gbr.items():
        if not s.startswith("cv:"):
            continue
        m = v["SRIC"]
        if CELL not in m["names"]:
            continue
        b = m["names"].index(CELL)
        out[int(s.split(":")[1])] = (s, np.array(m["cycle"])[np.array(m["battery"]) == b])
    return out


def gbr_cell(path):
    """SRIC-GBR: per-cell CV MAPE (mean over the 3 repetitions) of every cell"""
    g = json.load(open(path))["train-stats"]
    acc = {}
    for s, v in g.items():
        if s.startswith("cv:"):
            for n, (sape, cnt) in v["SRIC"]["per_battery"].items():
                acc.setdefault(n, []).append(100 * sape / cnt)
    return {n: float(np.mean(a)) for n, a in acc.items()}


def net_rows(model, folds, has2):
    """single-run MAPE (%) of `model` on CELL's rows with / without a 2 A cycle in the reference (mean over runs)"""
    with2, without = [], []
    for rep, (setting, cyc) in folds.items():
        f = setting.split(":")
        d = glob.glob(os.path.join(ROOT, "ic_study", "runs", "iccv_lf", f"{model}@*", f"cv_{f[1]}_{f[2]}"))
        assert len(d) == 1, (model, setting, d)
        for p in sorted(glob.glob(os.path.join(d[0], "seed*", causal_ref.pred_name(model)))):
            D = np.load(p)
            names = [str(D["names"][b]) for b in D["battery"]]
            sel = np.array([n == CELL for n in names])
            c, y, yp = D["cycle"][sel].astype(int), D["y_true"][sel].astype(float), D["y_pred"][sel].astype(float)
            m = np.array([has2[int(k)] for k in c])
            ape = 100 * np.abs(yp - y) / y
            with2.append(ape[m].mean())
            without.append(ape[~m].mean())
    return float(np.mean(with2)), float(np.mean(without)), len(with2)


def main():
    odd = charge_currents()
    rows2 = set(odd[CELL]["rows"])
    gbr = json.load(open(os.path.join(HERE, "results", "raw", "gbr_baselines_pred.json")))["train-stats"]
    folds = cv_rows(gbr)
    rows, f16raw, _, _ = registry._record(CELL, WINDOW)
    seq = folds[0][1]
    refs = causal_ref.reference_rows("online", (CELL, WINDOW), rows, f16raw, seq)
    has2 = {int(c): bool(set(map(int, refs[int(c)])) & rows2) for c in seq}
    for _, (_, cyc) in folds.items():
        assert set(map(int, cyc)) == set(has2), "the CV repetitions score different rows"
    from mtlsoh.data import _read_filtered, list_batteries
    path = {b["name"]: b["path"] for b in list_batteries()}[CELL]
    kept = set(_read_filtered(path, label_filter=False)["cycle index"].astype(int))

    cur = json.load(open(os.path.join(ROOT, "ic_study", "results", "summary_iccv_lf.json")))
    old = json.load(open(os.path.join(ROOT, "ic_study", "results", "summary_iccv_lf_archived.json")))
    models = {}
    for m in NETS:
        pb, pbo = cur[m]["all"]["per_battery"], old[m]["all"]["per_battery"]
        r = dict(causal=pb[CELL], earlier=pbo[CELL])
        for k in ("single", "ens"):
            r[f"mean55_{k}"] = float(np.mean([v[k] for v in pb.values()]))
            r[f"mean54_{k}"] = float(np.mean([v[k] for n, v in pb.items() if n != CELL]))
        if m in ("ICPINN-d", "ICReg-d"):
            r["rows_with_2A_ref"], r["rows_without"], r["n_runs"] = net_rows(m, folds, has2)
        models[m] = r
    g_now = gbr_cell(os.path.join(HERE, "results", "gbr_baselines.json"))
    g_old = gbr_cell(os.path.join(HERE, "results", "gbr_baselines_archived.json"))
    models["GBR:SRIC"] = dict(causal=g_now[CELL], earlier=g_old[CELL],
                              mean55=float(np.mean(list(g_now.values()))),
                              mean54=float(np.mean([v for n, v in g_now.items() if n != CELL])))
    # every finite feature record of the cell (paper/allrows.py); MAPE on the added records per repetition from the
    # per-cell MAPE on the scored rows and on all finite records (each the mean over the runs of the repetition)
    import pandas as pd
    feat = pd.read_csv(path).replace([np.inf, -np.inf], np.nan)
    finite = set(np.where(feat.notna().all(axis=1))[0].tolist())
    scored = set(map(int, seq))
    ar = json.load(open(os.path.join(HERE, "results", "allrows.json")))["settings"]
    for m, key in (("GBR:SRIC", "SRIC"), ("Ours", "Ours")):
        reps = [s for s in sorted(ar) if s.startswith("cv:") and CELL in ar[s][key]["per_cell"]]
        n_pub, n_all = ar[reps[0]][key]["per_cell_n"][CELL]
        assert (n_pub, n_all) == (len(scored), len(finite)), (n_pub, n_all, len(scored), len(finite))
        mp = [ar[s][key]["per_cell"][CELL] for s in reps]
        models[m]["finite_records"] = float(np.mean([b for _, b in mp]))
        models[m]["finite_records_added"] = float(np.mean([(n_all * b - n_pub * a) / (n_all - n_pub) for a, b in mp]))
    out = dict(cells_off_nominal_current=odd, cell=CELL,
               rows_2A=sorted(rows2), rows_2A_kept_by_whole_record_filter=sorted(rows2 & kept),
               n_scored=len(seq), n_scored_with_2A_reference=int(sum(has2.values())),
               last_scored_with_2A_reference=int(max(c for c, v in has2.items() if v)),
               n_finite_records=len(finite), finite_records_added=sorted(finite - scored),
               models=models)
    json.dump(out, open(os.path.join(HERE, "results", "rw1_case.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "models"}, indent=1))
    for m, r in models.items():
        print(m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
