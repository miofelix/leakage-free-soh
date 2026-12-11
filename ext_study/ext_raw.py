#!/usr/bin/env python
"""Incremental-capacity curves of the TJU cells, aligned row by row with PINN4SOH's feature CSVs (external validation).

Raw data: the Zenodo record 10.5281/zenodo.6405084 (Zhu et al., Nat. Commun. 13, 2261, 2022), Dataset_{1,2,3}*.zip,
fetched from the byte-identical Hugging Face mirror bsebench-org/tongji-voltage-relaxation-2022-raw (MD5 equal to the
Zenodo record) and extracted to data/raw/tju_hf/extracted/ (not tracked).  One CSV per cell, a sample every 30 s
(Datasets 1 and 2; 10 s in Dataset 3) or after a 5 mV change of the voltage, whichever comes first (during the CC
charge in 3.8-4.2 V: 1.3-5 mV per sample), columns time/s, Ecell/V, <I>/mA, Q discharge/mA.h, control/V, control/mA,
cycle number.  Each cycle is a
CC charge at the protocol current (0.25C, 0.5C or 1C) to 4.2 V, a CV phase at 4.2 V, a rest and a discharge.

Alignment.  PINN4SOH's CSV (external/PINN4SOH/data/TJU data/<batch>/<cell>.csv, one row per kept cycle) stores the
discharge capacity of the cycle and no cycle number; the row is assigned the raw cycle whose max(Q discharge)/1000
equals this capacity (to 1e-9 Ah; the first such cycle after the previous row's).  This capacity identifies the raw
cycle uniquely: in all 130 cells no row's capacity equals that of a second raw cycle of the cell (python -I
ext_study/ext_raw.py --check -> ext_study/results/tju_alignment.json, with the row -> raw cycle map in
ext_study/results/tju_row_cycle.json), so the curve depends on the label only through the identity of its
cycle.  The CSV's 'CC charge time' (CC duration between 4.0 and 4.2 V) is not reproduced to the second from the
event-logged raw samples (a sample every ~5 mV): the absolute difference to the raw cycle's duration has a median of
10-17 s per batch (about 1 % of the duration; 99th percentile at most 3 %), as large as the change between
neighbouring cycles, so this statistic can neither check nor replace the capacity match (the --check summary gives its
distribution per batch).

IC curve: the same function as ic_study/xjtu_raw.ic_curve (charge stage = the cycle's samples before its first
discharge sample; CC samples I >= 0.9 I_max and V <= 4.199 V plus the first sample at >= 4.199 V; Q by trapezoidal
integration of the current; Q(V) on the running maximum of V, linearly interpolated at the 33 edges of [3.80, 4.20] V;
channels Q inside the window and dQ/dV on 32 bins).  The window is the one of the XJTU study (same upper cut-off of
4.2 V and NCM/NCA chemistries); the charge starts near 3.1 V, far below the window, so there is no charge-start
transient.

  python -I ext_study/ext_raw.py  -> data/raw/derived/ext_ic_curves.npz  {"TJU|<batch>|<cell>": (n_csv_rows, 64)}
  python -I ext_study/ext_raw.py --check -> ext_study/results/tju_alignment.json (per batch: rows, rows whose capacity
      matches one / several raw cycles, distribution of the CC-duration difference) and ext_study/results/
      tju_row_cycle.json ({"TJU|<batch>|<cell>": raw cycle number of every CSV row}, so that the charges can be taken
      from the raw records without the capacity column: curves_from_map)
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RAW = os.path.join(ROOT, "data", "raw", "tju_hf", "extracted")
CSV = os.path.join(ROOT, "external", "PINN4SOH", "data", "TJU data")
OUT = os.path.join(ROOT, "data", "raw", "derived", "ext_ic_curves.npz")
BATCHES = ["Dataset_1_NCA_battery", "Dataset_2_NCM_battery", "Dataset_3_NCM_NCA_battery"]
LO, HI, NGRID = 3.80, 4.20, 32


def ic_curve(V, I, t, lo=LO, hi=HI):
    """ic_study/xjtu_raw.ic_curve, unchanged"""
    if len(I) < 3:
        return None
    imax = I.max()
    cc = (I >= 0.9 * imax) & (V <= 4.199)
    if cc.sum() < 10:
        return None
    idx = np.where(cc)[0]
    after = np.where(V[idx[-1] + 1:] >= 4.199)[0]
    if len(after):
        idx = np.append(idx, idx[-1] + 1 + after[0])
    q = np.concatenate([[0.0], np.cumsum(0.5 * (I[1:] + I[:-1]) * np.diff(t))]) / 3600.0
    v = np.maximum.accumulate(V[idx])
    qc = q[idx]
    if v[0] > lo + 1e-3 or v[-1] < hi - 2e-3:
        return None
    vu, first = np.unique(v, return_index=True)
    qu = qc[first]
    edges = np.linspace(lo, hi, NGRID + 1)
    qe = np.interp(edges, vu, qu)
    return np.concatenate([qe[1:] - qe[0], np.diff(qe) / np.diff(edges)])


def process(args):
    batch, fname = args
    raw = pd.read_csv(os.path.join(RAW, batch, fname))
    feat = pd.read_csv(os.path.join(CSV, batch, fname))
    cyc_ids, starts = np.unique(raw["cycle number"].values, return_index=True)
    order = np.argsort(starts)
    cyc_ids, starts = cyc_ids[order], starts[order]
    ends = np.append(starts[1:], len(raw))
    qd = raw["Q discharge/mA.h"].values
    cap = np.array([qd[a:b].max() / 1000.0 for a, b in zip(starts, ends)])
    rows, j0 = [], 0
    for r, c in enumerate(feat["capacity"].values):
        ok = np.where(np.abs(cap - c) < 1e-9)[0]
        ok = ok[ok >= j0]
        if len(ok) == 0:
            raise RuntimeError(f"{batch}/{fname}: CSV row {r} has no raw cycle with capacity {c}")
        rows.append(int(ok[0]))
        j0 = int(ok[0]) + 1
    V_all = raw["Ecell/V"].values.astype(np.float64)
    I_all = raw["<I>/mA"].values.astype(np.float64) / 1000.0
    t_all = raw["time/s"].values.astype(np.float64)
    arr = np.full((len(rows), 2 * NGRID), np.nan)
    vstart = np.full(len(rows), np.nan)
    cc_t = np.full(len(rows), np.nan)
    for k, j in enumerate(rows):
        a, b = starts[j], ends[j]
        I = I_all[a:b]
        dis = np.where(I < 0)[0]
        stop = dis[0] if len(dis) else len(I)
        V, I, t = V_all[a:a + stop], I[:stop], t_all[a:a + stop]
        if len(V):
            vstart[k] = V[0]
            m = (I >= 0.9 * I.max()) & (V >= 4.0) & (V <= 4.199) if len(I) else np.zeros(0, bool)
            if m.sum() > 2:
                cc_t[k] = t[m][-1] - t[m][0]
        x = ic_curve(V, I, t)
        if x is not None:
            arr[k] = x
    # median |CC duration - CSV 'CC charge time'| in s: a resolution figure, not a check of the alignment (docstring)
    agree = float(np.nanmedian(np.abs(cc_t - feat["CC charge time"].values)))
    return batch, fname, arr, np.array(rows), vstart, agree, len(cyc_ids)


def curves_from_map(batch, fname, cycles):
    """IC curves of the CSV rows of one cell from the charges of their raw cycles (`cycles`: the cell's entry of
    ext_study/results/tju_row_cycle.json), read without the discharge-capacity column: once a row is mapped to its
    cycle, its curve needs only the charge (tests/test_tju_alignment.py checks it against ext_ic_curves.npz)"""
    raw = pd.read_csv(os.path.join(RAW, batch, fname), usecols=["time/s", "Ecell/V", "<I>/mA", "cycle number"])
    cyc_ids, starts = np.unique(raw["cycle number"].values, return_index=True)
    order = np.argsort(starts)
    cyc_ids, starts = cyc_ids[order], starts[order]
    seg = {int(c): (a, b) for c, a, b in zip(cyc_ids, starts, np.append(starts[1:], len(raw)))}
    V_all = raw["Ecell/V"].values.astype(np.float64)
    I_all = raw["<I>/mA"].values.astype(np.float64) / 1000.0
    t_all = raw["time/s"].values.astype(np.float64)
    arr = np.full((len(cycles), 2 * NGRID), np.nan)
    for k, c in enumerate(cycles):
        a, b = seg[int(c)]
        dis = np.where(I_all[a:b] < 0)[0]
        stop = a + (dis[0] if len(dis) else b - a)
        x = ic_curve(V_all[a:stop], I_all[a:stop], t_all[a:stop])
        if x is not None:
            arr[k] = x
    return arr


def check(args):
    """alignment of one cell without the curves: rows, raw cycles whose capacity equals the row's (all, not only after
    the previous match), the matched raw cycle numbers, and the CC-duration difference to the CSV statistic"""
    batch, fname = args
    raw = pd.read_csv(os.path.join(RAW, batch, fname), usecols=["time/s", "Ecell/V", "<I>/mA", "Q discharge/mA.h",
                                                                 "cycle number"])
    feat = pd.read_csv(os.path.join(CSV, batch, fname))
    cyc_ids, starts = np.unique(raw["cycle number"].values, return_index=True)
    order = np.argsort(starts)
    cyc_ids, starts = cyc_ids[order], starts[order]
    ends = np.append(starts[1:], len(raw))
    qd = raw["Q discharge/mA.h"].values
    cap = np.array([qd[a:b].max() / 1000.0 for a, b in zip(starts, ends)])
    n_cand, rows, j0 = [], [], 0
    for c in feat["capacity"].values:
        allm = np.where(np.abs(cap - c) < 1e-9)[0]
        n_cand.append(len(allm))
        ok = allm[allm >= j0]
        rows.append(int(ok[0]))
        j0 = int(ok[0]) + 1
    V, I, t = (raw["Ecell/V"].values, raw["<I>/mA"].values / 1000.0, raw["time/s"].values)
    cc = np.full(len(rows), np.nan)
    for k, j in enumerate(rows):
        a, b = starts[j], ends[j]
        dis = np.where(I[a:b] < 0)[0]
        stop = a + (dis[0] if len(dis) else b - a)
        v, i, tt = V[a:stop], I[a:stop], t[a:stop]
        m = (i >= 0.9 * i.max()) & (v >= 4.0) & (v <= 4.199) if len(i) else np.zeros(0, bool)
        if m.sum() > 2:
            cc[k] = tt[m][-1] - tt[m][0]
    ref = feat["CC charge time"].values
    return batch, fname, np.array(n_cand), [int(cyc_ids[j]) for j in rows], cc - ref, ref


def run_check():
    import json
    jobs = [(b, f) for b in BATCHES for f in sorted(os.listdir(os.path.join(CSV, b)))]
    out, mapping = {}, {}
    with ProcessPoolExecutor(int(os.environ.get("NW", 24))) as ex:
        for batch, fname, n_cand, cyc, d, ref in ex.map(check, jobs):
            mapping[f"TJU|{batch}|{fname[:-4]}"] = cyc
            o = out.setdefault(batch, dict(cells=0, rows=0, rows_one_match=0, rows_several_matches=0, d=[], r=[]))
            o["cells"] += 1
            o["rows"] += len(n_cand)
            o["rows_one_match"] += int((n_cand == 1).sum())
            o["rows_several_matches"] += int((n_cand > 1).sum())
            ok = np.isfinite(d)
            o["d"] += list(np.abs(d[ok]))
            o["r"] += list(np.abs(d[ok]) / ref[ok])
    for o in out.values():
        d, r = np.array(o.pop("d")), np.array(o.pop("r"))
        o["cc_time_abs_diff_s"] = {q: float(np.percentile(d, p)) for q, p in (("median", 50), ("p90", 90), ("p99", 99))}
        o["cc_time_rel_diff"] = {q: float(np.percentile(r, p)) for q, p in (("median", 50), ("p90", 90), ("p99", 99))}
        o["cc_time_within_1s"] = float((d < 1.0).mean())
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(mapping, open(os.path.join(HERE, "results", "tju_row_cycle.json"), "w"))
    json.dump(out, open(os.path.join(HERE, "results", "tju_alignment.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def main():
    if "--check" in sys.argv:
        return run_check()
    jobs = [(b, f) for b in BATCHES for f in sorted(os.listdir(os.path.join(CSV, b)))]
    out, rep = {}, []
    with ProcessPoolExecutor(int(os.environ.get("NW", 24))) as ex:
        for batch, fname, arr, rows, vstart, agree, ncyc in ex.map(process, jobs):
            out[f"TJU|{batch}|{fname[:-4]}"] = arr.astype(np.float32)
            rep.append((batch, fname, len(rows), ncyc, float(np.isfinite(arr).all(1).mean()), float(np.nanmax(vstart)),
                        agree))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, **out)
    df = pd.DataFrame(rep, columns=["batch", "cell", "csv_rows", "raw_cycles", "coverage", "max_charge_start_V",
                                    "cc_time_median_abs_diff_s"])
    pd.set_option("display.width", 200)
    print(df.groupby("batch").agg(cells=("cell", "count"), rows=("csv_rows", "sum"), coverage=("coverage", "mean"),
                                  min_cov=("coverage", "min"), max_vstart=("max_charge_start_V", "max"),
                                  cc_time_median_abs_diff_s=("cc_time_median_abs_diff_s", "median")))
    print("rows without a curve:", int(sum((1 - c) * n for c, n in zip(df.coverage, df.csv_rows))), "of", int(df.csv_rows.sum()))


if __name__ == "__main__":
    sys.exit(main())
