#!/usr/bin/env python
"""Cell temperature during the estimation window of the XJTU charges (descriptive).

For every XJTU cell and raw cycle charged at its protocol's current (maximum charge current within 0.5 A of 4 or 6 A),
the CC part of the charge inside the 3.80--4.20 V window (current within 5% of that maximum) gives the mean recorded cell temperature over the window and the
temperature rise across it.  Early life: the first ten such cycles of a cell; late life: the last ten.  Cells are
grouped by their charge current (4 A: 2C, R2.5, R3, Satellite; 6 A: 3C, RW), with medians over the cells.  The raw
temperature_C channel is used as recorded (no compensation).

  python paper/xjtu_temperature.py -> paper/results/xjtu_temperature.json
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RAW = os.path.join(ROOT, "data", "raw", "xjtu_gdrive")
CURRENT = {"2C": 4, "R2.5": 4, "R3": 4, "satellite": 4, "3C": 6, "RW": 6}
V_LO, V_HI, N = 3.80, 4.20, 10


def protocol(name):
    return "satellite" if "satellite" in name else name.split("_")[0]


def window_temps(path):
    """[(mean temperature over the window, rise across it)] per cycle with a CC charge through the window"""
    data = sio.loadmat(path)["data"]
    out = []
    for i in range(data.shape[1]):
        c = data[0, i]
        v, a, T = (np.ravel(c[k]).astype(float) for k in ("voltage_V", "current_A", "temperature_C"))
        chg = a > 1.0
        if not chg.any():
            continue
        cc = chg & (a >= 0.95 * a[chg].max())
        w = cc & (v >= V_LO) & (v <= V_HI)
        if w.sum() < 5 or not np.isfinite(T[w]).all():
            continue
        out.append((float(T[w].mean()), float(T[w][-1] - T[w][0]), float(a[chg].max())))
    return out


def main():
    cells = {}
    for f in sorted(glob.glob(os.path.join(RAW, "Batch-*", "*.mat"))):
        name = os.path.basename(f)[:-4]
        if "battery" not in name:
            continue
        cur = CURRENT[protocol(name)]
        t = [x for x in window_temps(f) if abs(x[2] - cur) <= 0.5]     # cycles charged at the protocol's current
        early, late = t[:N], t[-N:]
        cells[name] = dict(protocol=protocol(name), current=cur, n_cycles=len(t),
                           early_mean=float(np.mean([x[0] for x in early])), late_mean=float(np.mean([x[0] for x in late])),
                           early_rise=float(np.mean([x[1] for x in early])), late_rise=float(np.mean([x[1] for x in late])))
    groups = {}
    for cur in (4, 6):
        g = [c for c in cells.values() if c["current"] == cur]
        groups[f"{cur} A"] = {k: float(np.median([c[k] for c in g])) for k in
                              ("early_mean", "late_mean", "early_rise", "late_rise")} | {"n_cells": len(g)}
    per_protocol = {}
    for p in CURRENT:
        g = [c for c in cells.values() if c["protocol"] == p]
        per_protocol[p] = {k: float(np.median([c[k] for c in g])) for k in
                           ("early_mean", "late_mean", "early_rise", "late_rise")} | {"n_cells": len(g)}
    out = dict(method=__doc__.split("\n\n")[1].replace("\n", " "), groups=groups, per_protocol=per_protocol, cells=cells)
    json.dump(out, open(os.path.join(HERE, "results", "xjtu_temperature.json"), "w"), indent=1)
    print(json.dumps(groups, indent=1))
    print(json.dumps(per_protocol, indent=1))


if __name__ == "__main__":
    main()
