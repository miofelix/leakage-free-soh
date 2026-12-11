#!/usr/bin/env python
"""Position of the main IC peak of the XJTU cells early in life and at the end of the test (Section 2.2 of the paper).

For every cell: the dQ/dV channel of the wide-window curves (3.60-4.19 V, 32 bins of 18.4 mV; the curves of Fig. 1d,
data/raw/derived/ic_curves.npz key '<cell>|w36') on the rows kept by the PINN4SOH three-sigma filter, the mean of the
first ten and of the last ten finite curves, and the peak voltage of each mean curve from a three-point parabolic
refinement of its largest bin.  Summaries per charge current (4 A: 2C, R2.5, R3, Satellite; 6 A: 3C, RW) and per protocol:
early-life peak voltage and its shift by the end of the test (median, range over the cells).

  python paper/peak_shift.py -> paper/results/peak_shift.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "ic_study"))
from mtlsoh.data import _read_filtered, list_batteries  # noqa: E402
import icdata  # noqa: E402

EDGES = np.linspace(3.60, 4.19, 33)
MID = (EDGES[:-1] + EDGES[1:]) / 2
CURRENT = {"2C": "4 A", "R2.5": "4 A", "R3": "4 A", "satellite": "4 A", "3C": "6 A", "RW": "6 A"}
N_AVG = 10


def peak(c):
    """voltage of the maximum of a binned dQ/dV curve, refined by a parabola through the largest bin and its neighbours"""
    i = int(np.argmax(c))
    if 0 < i < len(c) - 1:
        y0, y1, y2 = c[i - 1], c[i], c[i + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        return float(MID[i] + off * (MID[1] - MID[0]))
    return float(MID[i])


def summary(vals):
    v = np.asarray(vals, float)
    return dict(n=len(v), median=float(np.median(v)), min=float(v.min()), max=float(v.max()),
                q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)))


def main():
    z = icdata._npz()
    cells = {}
    for b in list_batteries():
        name = b["name"]
        rows = _read_filtered(b["path"], label_filter=True)["cycle index"].values.astype(int)
        c = z[f"{name}|w36"].astype(np.float64)[rows]
        c = c[np.isfinite(c).all(1)][:, 32:]                        # dQ/dV channel
        early, late = peak(c[:N_AVG].mean(0)), peak(c[-N_AVG:].mean(0))
        cells[name] = dict(protocol=b["batch"], current=CURRENT[b["batch"]], early_V=early, late_V=late,
                           shift_mV=1000 * (late - early))
    out = dict(method=__doc__.split("\n\n")[1].strip(), cells=cells, by_current={}, by_protocol={})
    for key, field in (("by_current", "current"), ("by_protocol", "protocol")):
        for g in sorted({v[field] for v in cells.values()}):
            sel = [v for v in cells.values() if v[field] == g]
            out[key][g] = dict(early_V=summary([v["early_V"] for v in sel]),
                               shift_mV=summary([v["shift_mV"] for v in sel]))
    e4, e6 = out["by_current"]["4 A"]["early_V"]["median"], out["by_current"]["6 A"]["early_V"]["median"]
    out["current_shift_mV"] = 1000 * (e6 - e4)
    json.dump(out, open(os.path.join(HERE, "results", "peak_shift.json"), "w"), indent=1)
    for g, s in out["by_current"].items():
        print(g, "early %.3f V (%.3f-%.3f)" % (s["early_V"]["median"], s["early_V"]["min"], s["early_V"]["max"]),
              "shift %.0f mV (%.0f-%.0f; IQR %.0f-%.0f)" % (s["shift_mV"]["median"], s["shift_mV"]["min"],
                                                          s["shift_mV"]["max"], s["shift_mV"]["q25"], s["shift_mV"]["q75"]))
    print("6 A - 4 A early-life peak: %.0f mV" % out["current_shift_mV"])


if __name__ == "__main__":
    main()
