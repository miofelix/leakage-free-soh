#!/usr/bin/env python
"""Cycle-to-cycle scatter of the measured SOH labels: a floor for the practical
meaning of MAPE differences.

For every cell whose label is the discharge capacity measured in every cycle (XJTU 2C and 3C, measured at 1C; R2.5 is
left out, its discharge rate changes from cycle to cycle; TJU, all 130 cells), the relative deviation of each kept
row's label (rows kept by the whole-record three-sigma filter of the leakage-free protocol, which filters on the
features only) from a local quadratic fit over 9 consecutive rows (Savitzky-Golay filter, centred; the trend of the capacity removed, which a
running median would follow exactly on a monotone stretch), in %.

  python paper/label_noise.py -> paper/results/label_noise.json  {group: {cells, rows, median, mean, p90}}
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "ext_study"))


def dev(y, w=9):
    from scipy.signal import savgol_filter
    fit = savgol_filter(y, w, 2)
    h = w // 2
    return 100 * np.abs(y[h:-h] - fit[h:-h]) / fit[h:-h]


def summary(vals, cells):
    v = np.concatenate(vals)
    return dict(cells=cells, rows=int(len(v)), median=float(np.median(v)), mean=float(v.mean()),
                p90=float(np.percentile(v, 90)))


def main():
    from mtlsoh.data import _read_filtered, list_batteries
    out, groups = {}, {}
    for b in list_batteries():
        if b["batch"] in ("2C", "3C"):
            df = _read_filtered(b["path"], label_filter=False)
            groups.setdefault(f"XJTU {b['batch']}", []).append(dev(df["capacity"].values.astype(np.float64)))
    import ext_data as D
    for n, b in D.BATS.items():
        if b["group"].startswith("TJU"):
            df = D.read_filtered(n, label_filter=False)
            groups.setdefault(b["group"], []).append(dev(df["capacity"].values.astype(np.float64)))
    for g, v in groups.items():
        out[g] = summary(v, len(v))
    out["XJTU 2C+3C"] = summary(groups["XJTU 2C"] + groups["XJTU 3C"], len(groups["XJTU 2C"]) + len(groups["XJTU 3C"]))
    out["TJU"] = summary([x for g in ("TJU-NCA", "TJU-NCM", "TJU-NCMNCA") for x in groups[g]], 130)
    json.dump(out, open(os.path.join(HERE, "results", "label_noise.json"), "w"), indent=1)
    for g, v in out.items():
        print(g, {k: round(x, 3) if isinstance(x, float) else x for k, x in v.items()})


if __name__ == "__main__":
    main()
