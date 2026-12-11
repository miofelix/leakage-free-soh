#!/usr/bin/env python
"""XJTU battery-level CV scored against measured capacities (sensitivity to the interpolated labels).

The SOH label of the 2C, 3C and R2.5 cells is the measured discharge capacity of the same cycle; that of the R3, RW
and Satellite cells is a capacity trajectory interpolated between periodic capacity tests (the raw cycles whose
description contains '[test capacity]'), and no feature row is a capacity-test cycle.  For those 24 cells every
capacity test whose immediately preceding raw cycle is a scored feature row gives a measured target: the estimate of
that row against the test's discharge capacity / 2 Ah (one cycle apart).  For the 31 other cells the label already is
the measured capacity, and their per-cell CV MAPE is used as it is.

Per cell: MAPE averaged over the three CV repetitions (networks: mean over the seeds of the single-run MAPE), as in the
paper's paired CV statistics; SRIC-GBR against PI-MTL (and PINN4SOH), protocol-stratified bootstrap SE.  The same matched
rows are also scored against their interpolated labels.

  python paper/measured_capacity.py -> paper/results/measured_capacity.json
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
from mtlsoh.data import list_batteries  # noqa: E402
from make_tables import CVS, PROTO, paired_cv  # noqa: E402

RAW = os.path.join(ROOT, "data", "raw", "xjtu_gdrive")
NPZ = os.path.join(ROOT, "data", "raw", "derived", "ic_curves.npz")
INTERP = ("R3", "RW", "satellite")
NETS = {"Ours": "PI-MTL", "PINN": "PINN4SOH"}


def tests_of(name):
    """{index of the raw cycle preceding a capacity test: measured SOH of that test}"""
    f = glob.glob(os.path.join(RAW, "Batch-*", f"{name}.mat"))
    assert len(f) == 1, (name, f)
    d = sio.loadmat(f[0])
    data, summ = d["data"], d["summary"][0, 0]
    cap = np.ravel(summ["discharge_capacity_Ah"]).astype(np.float64)
    desc = [str(np.ravel(data[0, i]["description"])[0]) for i in range(data.shape[1])]
    return {i - 1: cap[i] / 2.0 for i, s in enumerate(desc) if "[test capacity]" in s and i > 0}


def predictions():
    """{model: {setting: list over seeds of {(battery, row): estimate}}}, leakage-free CV"""
    out = defaultdict(dict)
    raw = json.load(open(os.path.join(HERE, "results", "raw", "gbr_baselines_pred.json")))["train-stats"]
    for s in CVS:
        g = raw[s]["SRIC"]
        out["GBR:SRIC"][s] = [{(g["names"][b], int(c)): float(p) for b, c, p in zip(g["battery"], g["cycle"], g["pred"])}]
    for m in NETS:
        d = glob.glob(os.path.join(ROOT, "ic_study", "runs", "iccv_lf", f"{m}@*"))
        assert len(d) == 1, d
        for s in CVS:
            runs = []
            for f in sorted(glob.glob(os.path.join(d[0], s.replace(":", "_"), "seed*", "pred.npz"))):
                z = np.load(f)
                names = [str(n) for n in z["names"]]
                runs.append({(names[b], int(c)): float(p) for b, c, p in zip(z["battery"], z["cycle"], z["y_pred"])})
            assert len(runs) == 3, (m, s, len(runs))
            out[m][s] = runs
    return out


def labels():
    from mtlsoh.data import build_split
    sp = build_split("all", normalization="train-stats")
    return {(ps.names[b], int(c)): float(y) for ps in (sp["train_all"], sp["test"])
            for b, c, y in zip(ps.battery, ps.cycle, ps.y1)}


def main():
    z = np.load(NPZ)
    lab = labels()
    P = predictions()
    cells = [b["name"] for b in list_batteries()]
    targets = {}                                       # cell -> {feature row: measured SOH}
    for n in cells:
        if PROTO[n] not in INTERP:
            continue
        rc = z[f"{n}|raw_cycle"]
        pre = tests_of(n)
        targets[n] = {r: pre[int(c)] for r, c in enumerate(rc) if int(c) in pre}
    per = {m: {} for m in P}
    per_interp = {m: {} for m in P}
    n_match = defaultdict(int)
    for m, bys in P.items():
        for n in cells:
            meas, itp = [], []
            for s, runs in bys.items():
                for run in runs:
                    keys = [k for k in run if k[0] == n]
                    if not keys:
                        continue                       # the cell is not tested in this fold
                    if n in targets:
                        ks = [k for k in keys if k[1] in targets[n]]
                        if not ks:
                            continue
                        y = np.array([targets[n][k[1]] for k in ks])
                        yl = np.array([lab[k] for k in ks])
                        p = np.array([run[k] for k in ks])
                        meas.append(100 * np.mean(np.abs(p - y) / y))
                        itp.append(100 * np.mean(np.abs(p - yl) / yl))
                        if m == "GBR:SRIC":
                            n_match[n] += len(ks)
                    else:
                        y = np.array([lab[k] for k in keys])
                        p = np.array([run[k] for k in keys])
                        meas.append(100 * np.mean(np.abs(p - y) / y))
            if meas:
                per[m][n] = float(np.mean(meas))
            if itp:
                per_interp[m][n] = float(np.mean(itp))
    out = dict(method=__doc__.split("\n\n")[1].strip(), n_rows_per_repetition={n: v / 3 for n, v in n_match.items()},
               groups={})
    groups = {"measured label (2C, 3C, R2.5)": lambda n: PROTO[n] not in INTERP,
              # the R2.5 discharge rate cycles through 0.5-5C; 2C and 3C discharge at 1C
              "measured label, fixed 1C discharge (2C, 3C)": lambda n: PROTO[n] in ("2C", "3C"),
              "capacity tests (R3, RW, Satellite)": lambda n: PROTO[n] in INTERP, "all 55 cells": lambda n: True}
    for g, keep in groups.items():
        sel = {m: {n: v for n, v in per[m].items() if keep(n)} for m in per}
        res = dict(n_cells=len(sel["GBR:SRIC"]), mape={m: float(np.mean(list(v.values()))) for m, v in sel.items()})
        for m in NETS:
            res[f"SRIC-GBR vs {NETS[m]}"] = paired_cv(sel["GBR:SRIC"], sel[m])
        if g.startswith("capacity"):
            si = {m: {n: v for n, v in per_interp[m].items()} for m in per_interp}
            res["same rows, interpolated label"] = dict(mape={m: float(np.mean(list(v.values()))) for m, v in si.items()},
                                                        **{f"SRIC-GBR vs {NETS[m]}": paired_cv(si["GBR:SRIC"], si[m])
                                                           for m in NETS})
            res["matched rows (all cells, per repetition)"] = int(sum(n_match.values()) / 3)
        out["groups"][g] = res
    out["per_cell"] = per
    json.dump(out, open(os.path.join(HERE, "results", "measured_capacity.json"), "w"), indent=1)
    for g, r in out["groups"].items():
        c = r["SRIC-GBR vs PI-MTL"]
        print(f"{g}: n={r['n_cells']} MAPE " + ", ".join(f"{k} {v:.3f}" for k, v in r["mape"].items())
              + f" | vs PI-MTL {c['mean']:+.3f}+-{c['se']:.3f} won {c['wins']}/{c['n']}")
        if "same rows, interpolated label" in r:
            s = r["same rows, interpolated label"]
            print("   same rows vs interpolated label:", {k: round(v, 3) for k, v in s["mape"].items()},
                  "matched rows/rep", r["matched rows (all cells, per repetition)"])


if __name__ == "__main__":
    main()
