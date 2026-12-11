#!/usr/bin/env python
"""Charge-start transient of the partial-CC IC curves: which cycles' IC windows begin inside the voltage transient
that follows the current step at the start of the charge.

When a charge starts shortly below the window bottom V_lo, the cell has not reached quasi-steady CC polarisation by
the time it passes V_lo: the bottom bins of the window then measure the polarisation build-up (dV/dt far above the
thermodynamic slope, dQ/dV far too small), and because the Q channel is cumulative from V_lo, every Q value of the
curve is shifted too (xjtu_raw.ic_curve only rejects cycles whose CC segment starts above V_lo).  How often this
happens depends on the protocol: in the satellite protocol deep and partial discharges alternate, so the charge-start
voltage follows the discharge schedule; at 6 A (3C, RW) the time to reach a given voltage shrinks with ageing (growing
resistance), so late-life cycles start inside the transient of any low window.

This script
  1. computes, for every CSV row (the raw cycle matched by xjtu_raw.process, stored as <battery>|raw_cycle in
     ic_curves.npz), the lead time: seconds from the first CC sample (I >= 0.9 I_max, as in ic_curve) to the first CC
     sample whose running-maximum voltage reaches each level in LEVELS (NaN when the CC segment starts above the
     level), and the CC start voltage -> data/raw/derived/ic_leadtime.npz;
  2. measures the distortion of the w38 curve as a function of the lead time to 3.80 V against a local reference
     (median of the same battery's rows within +-10 rows whose lead time is >= 300 s): first dQ/dV bin and Q(4.2) -
     Q(3.8), per charge current;
  3. defines the clean rows of a window: lead time to V_lo >= TMIN[current] (clean_mask()).

  python ic_study/transient.py  -> data/raw/derived/ic_leadtime.npz, ic_study/results/transient.json / .md
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
import xjtu_raw  # noqa: E402

LEVELS = (3.70, 3.75, 3.80, 3.90, 4.00)
WINDOW_LO = {"w40": 4.00, "w39": 3.90, "w38": 3.80, "w38b": 3.80, "w375": 3.75, "w37": 3.70}
OUT = os.path.join(ROOT, "data", "raw", "derived", "ic_leadtime.npz")
BINS = [0, 15, 30, 60, 90, 120, 180, 240, 300, np.inf]
_L = None


def lead_times(V, I, t):
    """(lead time in s to each level, CC start voltage) of one charge stage"""
    nan = (np.full(len(LEVELS), np.nan), np.nan)
    if len(I) < 3:
        return nan
    cc = (I >= 0.9 * I.max()) & (V <= 4.199)
    idx = np.where(cc)[0]
    if len(idx) < 10:
        return nan
    v = np.maximum.accumulate(V[idx])
    tt = t[idx]
    out = np.full(len(LEVELS), np.nan)
    for i, lev in enumerate(LEVELS):
        if v[0] > lev + 1e-3 or v[-1] < lev:
            continue
        out[i] = tt[np.argmax(v >= lev)] - tt[0]
    return out, float(V[idx[0]])


def process(args):
    mat_path, rows = args
    name = os.path.basename(mat_path)[:-4]
    data = sio.loadmat(mat_path)["data"][0]
    lt = np.full((len(rows), len(LEVELS)), np.nan)
    v0 = np.full(len(rows), np.nan)
    for k, j in enumerate(rows):
        V, I, t, _ = xjtu_raw.charge_stage(data[j])
        lt[k], v0[k] = lead_times(V, I, t)
    return name, lt, v0


def extract():
    import glob
    z = np.load(xjtu_raw.OUT)
    mats = sorted(glob.glob(os.path.join(xjtu_raw.RAW, "Batch-*", "*.mat")))
    jobs = [(m, z[f"{os.path.basename(m)[:-4]}|raw_cycle"]) for m in mats]
    save = {"levels": np.array(LEVELS)}
    with ProcessPoolExecutor(max_workers=28) as ex:
        for name, lt, v0 in ex.map(process, jobs):
            save[f"{name}|lead"] = lt
            save[f"{name}|v_cc_start"] = v0
            save[f"{name}|imax"] = z[f"{name}|charge_imax"]
    np.savez_compressed(OUT, **save)
    print("saved", OUT)


def _lead():
    global _L
    if _L is None:
        if not os.path.exists(OUT):
            raise FileNotFoundError(f"{OUT} missing: run ic_study/transient.py")
        _L = dict(np.load(OUT))
    return _L


def lead(name: str, level: float) -> np.ndarray:
    """lead time (s) of every CSV row of a battery to a voltage level (NaN: the charge starts above it)"""
    z = _lead()
    return z[f"{name}|lead"][:, list(z["levels"]).index(level)]


def current_class(name: str) -> int:
    """charge current of the battery's protocol, rounded (4 or 6 A)"""
    return int(round(np.median(_lead()[f"{name}|imax"])))


TMIN = {4: 120.0, 6: 120.0}


def clean_mask(name: str, window: str = "w38", tmin: dict | None = None) -> np.ndarray:
    """True for the CSV rows whose window starts >= TMIN s after the start of CC charging (and is covered)"""
    tmin = tmin or TMIN
    lt = lead(name, WINDOW_LO[window])
    return np.isfinite(lt) & (lt >= tmin[current_class(name)])


def distortion():
    """w38 first dQ/dV bin and Q(4.2)-Q(3.8) relative to the local long-lead reference, by lead-time bin"""
    from mtlsoh.data import list_batteries
    import icdata
    z = icdata._npz()
    res = {}
    for b in list_batteries():
        name = b["name"]
        a = z[f"{name}|w38"].astype(np.float64)
        lt = lead(name, 3.80)
        first, qtot = a[:, 32], a[:, 31]
        long_ = np.isfinite(lt) & (lt >= 300) & np.isfinite(first)
        for k in range(len(a)):
            if not np.isfinite(lt[k]) or not np.isfinite(first[k]):
                continue
            nb = np.arange(max(0, k - 10), min(len(a), k + 11))
            nb = nb[(nb != k) & long_[nb]]
            if len(nb) < 3:
                continue
            key = (b["batch"], current_class(name))
            res.setdefault(key, []).append((lt[k], first[k] / np.median(first[nb]), qtot[k] / np.median(qtot[nb])))
    out = {}
    for (batch, cur), v in sorted(res.items()):
        v = np.array(v)
        rows = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            s = v[(v[:, 0] >= lo) & (v[:, 0] < hi)]
            if len(s):
                rows.append(dict(lo=lo, hi=float(hi), n=len(s), first_bin=float(np.median(s[:, 1])),
                                 q_window=float(np.median(s[:, 2]))))
        out[f"{batch}|{cur}A"] = rows
    return out


def shares():
    """share of the rows kept by the 3-sigma filter (train-stats rule) whose lead time to each window bottom is
    below 60 / 120 / 180 s, per protocol"""
    from mtlsoh.data import BATCHES, list_batteries
    import icdata
    out = {}
    for w, lo in WINDOW_LO.items():
        for batch in BATCHES:
            lts = []
            for b in list_batteries():
                if b["batch"] != batch:
                    continue
                rows = icdata.filtered_rows(b["name"], "train-stats")
                lts.append(lead(b["name"], lo)[rows])
            lt = np.concatenate(lts)
            cov = np.isfinite(lt)
            out[f"{w}|{batch}"] = dict(n=int(len(lt)), not_covered=float(1 - cov.mean()),
                                       **{f"lt{s}": float(np.mean(cov & (np.nan_to_num(lt, nan=1e9) < s)))
                                          for s in (60, 120, 180)})
    return out


def main():
    if not os.path.exists(OUT) or "--extract" in sys.argv:
        extract()
    res = dict(distortion=distortion(), shares=shares())
    json.dump(res, open(os.path.join(HERE, "results", "transient.json"), "w"), indent=1)
    md = ["### Charge-start transient: w38 curve vs lead time to 3.80 V (median ratio to the local reference)", "",
          "Reference: median of the same battery's rows within +-10 rows whose lead time is >= 300 s.", "",
          "| protocol | current | lead time (s) | rows | first dQ/dV bin | Q(4.2)-Q(3.8) |", "|---|---|---|---|---|---|"]
    for key, rows in res["distortion"].items():
        batch, cur = key.split("|")
        for r in rows:
            md.append(f"| {batch} | {cur} | {r['lo']:g}-{r['hi']:g} | {r['n']} | {r['first_bin']:.3f} | "
                      f"{r['q_window']:.3f} |")
    md += ["", "### Share of filtered rows whose charge starts < 60 / 120 / 180 s before the window bottom "
               "(not covered: starts above it)", "",
           "| window | " + " | ".join(xjtu_raw_b for xjtu_raw_b in ["2C", "3C", "R2.5", "R3", "RW", "satellite"]) + " |",
           "|---|---|---|---|---|---|---|"]
    for w in WINDOW_LO:
        cells = []
        for batch in ["2C", "3C", "R2.5", "R3", "RW", "satellite"]:
            s = res["shares"][f"{w}|{batch}"]
            cells.append(f"{100 * s['lt60']:.0f} / {100 * s['lt120']:.0f} / {100 * s['lt180']:.0f} "
                         f"(nc {100 * s['not_covered']:.0f})")
        md.append(f"| {w} | " + " | ".join(cells) + " |")
    open(os.path.join(HERE, "results", "transient.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
