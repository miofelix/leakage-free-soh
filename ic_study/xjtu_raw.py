#!/usr/bin/env python
"""Incremental-capacity (IC) curves of the XJTU cells, aligned row by row with PINN4SOH's feature CSVs.

Raw data: the per-battery .mat files of the XJTU battery dataset (Wang et al., Nat. Commun. 2024), downloaded from the
Google Drive folder linked on the dataset authors' page (https://wang-fujin.github.io/), which also links Zenodo record
10963339 (checked on 2C battery 1: same size, identical content over the first 5.3 MB of the Zenodo archive, which could
not be downloaded in full here), placed under data/raw/xjtu_gdrive/Batch-*/ (not tracked).  Each .mat holds one struct per
cycle (voltage_V, current_A, capacity_Ah, relative_time_min, ... sampled at 1 Hz); a cycle's charge stage is the
segment before the second reset of relative_time_min to 0.

Alignment.  PINN4SOH's CSV (data/XJTU/<battery>.csv, one row per kept cycle, before the 3-sigma filter) does not keep
every raw cycle (capacity-test cycles, cycles with another charge current and a few others are missing).  Its CV-phase
statistics are reproduced exactly from the raw data (CV window: 0.1 A <= I <= 0.5 A of the charge stage), so every
CSV row is matched to the first raw cycle after the previous match whose CV duration (s) and CV mean current agree
(to 0.02 s and 1e-4 A); the script stops if a row has no such cycle.  For batches 1-3 the matched raw discharge
capacities equal the CSV labels exactly; for R3, RW and Satellite the CSV label is the capacity trajectory interpolated
from the capacity-test cycles (the dataset authors' get_degradation_trajectory), so it differs from the raw value.

IC curve of one cycle (dQ/dV and Q on a 32-point voltage grid of a partial CC window).
CC samples of the charge stage: I >= 0.9 * (the stage's maximum current) and V <= 4.199 V, plus the first
sample at >= 4.199 V after them (the CC -> CV switch; at 1 Hz the last CC sample is often at ~4.1977 V).  Q(V) is the
charge accumulated since the start of the charge stage, as a function of the running maximum of V (removes 1-sample
voltage dips); on the 33 edges of a uniform grid over [V_lo, V_hi] it is linearly interpolated; the two channels are
  Q   : Q(edge_i+1) - Q(V_lo), i = 0..31  (charge accumulated inside the window up to each grid point, Ah)
  dQdV: (Q(edge_i+1) - Q(edge_i)) / dV  (Ah/V on 32 bins).
A cycle whose CC samples do not cover the window (charge starting above V_lo) gets NaN and is reported.

Windows: 'w40' = [4.00, 4.20] V (close to the CC window of PINN4SOH's voltage statistics, which is 4.00-4.195 V: the
samples at <= 4.195 V before the first one at >= 4.199 V), 'w38' = [3.80, 4.20] V, 'w36' = [3.60, 4.19] V (the
default IC range of the dataset authors' preprocessing library).

Known limitations (the derived curves are kept unchanged so that every result of the study uses the same inputs):
* charge-start transient: a cycle whose CC segment starts just below V_lo is kept, but the lowest bins then measure
  the polarisation build-up after the current step, and the cumulative Q channel is shifted as a whole
  (ic_study/transient.py quantifies it; summarize_ic.py reports results without those rows);
* the CC mask is applied over the whole charge stage: CV samples whose voltage dips below 4.199 V while I >= 0.9 I_max
  count as CC, so the appended top sample can lie in the CV phase (Q(4.2) and the last bin of ~0.8% of rows; a
  negligible effect, <= 0.006 percentage points, on the input comparisons);
* windows ending at 4.20 V: the top sample is usually just below 4.2 V (median 4.1994 V) and np.interp clamps, so the
  last bin covers only part of its width (one noisy value per curve).

  python ic_study/xjtu_raw.py  -> data/raw/derived/ic_curves.npz (+ a coverage / alignment report on stdout)
"""
from __future__ import annotations

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RAW = os.path.join(ROOT, "data", "raw", "xjtu_gdrive")
CSV = os.path.join(ROOT, "data", "XJTU")
OUT = os.path.join(ROOT, "data", "raw", "derived", "ic_curves.npz")
WINDOWS = {"w40": (4.00, 4.20), "w38": (3.80, 4.20), "w36": (3.60, 4.19)}
NGRID = 32


def charge_stage(c):
    V = np.ravel(c["voltage_V"]).astype(np.float64)
    I = np.ravel(c["current_A"]).astype(np.float64)
    t = np.ravel(c["relative_time_min"]).astype(np.float64) * 60.0
    Q = np.ravel(c["capacity_Ah"]).astype(np.float64)
    seg = np.append(np.where(t == 0)[0], len(V))
    a, b = seg[0], seg[1]
    return V[a:b], I[a:b], t[a:b], Q[a:b]


def cv_signature(V, I, t):
    cv = (I >= 0.1) & (I <= 0.5)
    if cv.sum() < 3:
        return np.nan, np.nan
    tt = t[cv]
    return tt[-1] - tt[0], I[cv].mean()


def ic_curve(V, I, t, lo, hi):
    if len(I) < 3:
        return None
    imax = I.max()
    cc = (I >= 0.9 * imax) & (V <= 4.199)
    if cc.sum() < 10:
        return None
    idx = np.where(cc)[0]
    # at 1 Hz the last CC sample often sits at ~4.1977 V; add the first sample at >= 4.199 V after it (the CC -> CV
    # switch), so that the interpolation reaches the top of a window ending at 4.20 V
    after = np.where(V[idx[-1] + 1:] >= 4.199)[0]
    if len(after):
        idx = np.append(idx, idx[-1] + 1 + after[0])
    # charge accumulated since the start of the stage, by trapezoidal integration of the current
    q = np.concatenate([[0.0], np.cumsum(0.5 * (I[1:] + I[:-1]) * np.diff(t))]) / 3600.0
    v = np.maximum.accumulate(V[idx])
    qc = q[idx]
    if v[0] > lo + 1e-3 or v[-1] < hi - 2e-3:
        return None                      # the CC samples do not cover the window
    vu, first = np.unique(v, return_index=True)
    qu = qc[first]
    edges = np.linspace(lo, hi, NGRID + 1)
    qe = np.interp(edges, vu, qu)
    return np.concatenate([qe[1:] - qe[0], np.diff(qe) / np.diff(edges)])


def process(mat_path):
    name = os.path.basename(mat_path)[:-4]
    csv_path = os.path.join(CSV, name + ".csv")
    df = pd.read_csv(csv_path)
    d = sio.loadmat(mat_path)
    data = d["data"][0]
    dc = np.ravel(d["summary"][0, 0]["discharge_capacity_Ah"]).astype(np.float64)
    stages = [charge_stage(c) for c in data]
    sig = np.array([cv_signature(V, I, t) for V, I, t, _ in stages])
    rows = []
    j0 = 0
    for r in range(len(df)):
        tcv, imean = df["CV charge time"].iloc[r], df["current mean"].iloc[r]
        ok = np.where((np.abs(sig[:, 0] - tcv) < 0.02) & (np.abs(sig[:, 1] - imean) < 1e-4))[0]
        ok = ok[ok >= j0]
        if len(ok) == 0:
            raise RuntimeError(f"{name}: CSV row {r} has no matching raw cycle")
        j = int(ok[0])
        rows.append(j)
        j0 = j + 1
    rows = np.array(rows)
    cap_err = np.abs(dc[rows] - df["capacity"].values)
    ic = {}
    for w, (lo, hi) in WINDOWS.items():
        arr = np.full((len(rows), 2 * NGRID), np.nan)
        for k, j in enumerate(rows):
            V, I, t, _ = stages[j]
            x = ic_curve(V, I, t, lo, hi)
            if x is not None:
                arr[k] = x
        ic[w] = arr
    imax = np.array([stages[j][1].max() for j in rows])
    vstart = np.array([stages[j][0][0] if len(stages[j][0]) else np.nan for j in rows])
    return name, rows, cap_err, ic, imax, vstart


def main():
    mats = sorted(glob.glob(os.path.join(RAW, "Batch-*", "*.mat")))
    assert len(mats) == 55, len(mats)
    out = {}
    with ProcessPoolExecutor(max_workers=28) as ex:
        for name, rows, cap_err, ic, imax, vstart in ex.map(process, mats):
            out[name] = (rows, cap_err, ic, imax, vstart)
            cov = {w: f"{np.isfinite(a).all(1).mean():.3f}" for w, a in ic.items()}
            print(f"{name:28s} rows {len(rows):4d}  raw cycles used {rows[0]}..{rows[-1]}  max |cap diff| "
                  f"{cap_err.max():.4f}  charge I {np.median(imax):.2f} A (min {imax.min():.2f})  start V "
                  f"{np.nanmedian(vstart):.3f} (max {np.nanmax(vstart):.3f})  coverage {cov}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    save = {}
    for name, (rows, cap_err, ic, imax, vstart) in out.items():
        save[f"{name}|raw_cycle"] = rows
        save[f"{name}|charge_imax"] = imax
        save[f"{name}|charge_vstart"] = vstart
        for w, a in ic.items():
            save[f"{name}|{w}"] = a.astype(np.float32)
    np.savez_compressed(OUT, **save)
    print("saved", OUT)


if __name__ == "__main__":
    sys.exit(main())
