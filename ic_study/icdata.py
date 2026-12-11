"""IC-curve inputs aligned with the PairSets of mtlsoh.data.build_split.

ic_study/xjtu_raw.py writes the IC curves (dQ/dV and Q on a 32-point voltage grid, 64 values per cycle) of every
CSV row of every battery to data/raw/derived/ic_curves.npz.  This module attaches them to the consecutive-cycle pairs
of a split, so that every comparison uses exactly the samples, labels and splits of the reproduction:

* a PairSet stores the battery and the CSV row ("cycle") of x1; the CSV row of x2 is the next row of the same
  battery that survives the 3-sigma filter (recomputed here with mtlsoh.data._read_filtered, label filter on for the
  paper's scaling and off for the training-statistics scaling, as in mtlsoh.data);
* NaN curves (cycles whose charge starts above the window, only for windows below 4.0 V) are forward- then
  backward-filled within the battery (the last available curve; reported by coverage()), over the battery's CSV rows
  before the 3-sigma filter, so a kept row can inherit the curve of a filtered row (5 of 22,140 w38 rows);
* scaling mirrors the two protocols of mtlsoh.data, element-wise over the 64 values: "min-max" = per battery over its
  own filtered rows (the paper's protocol, with its whole-life look-ahead), "train-stats" = over the filtered rows of
  the training batteries only.  Both map to [-1, 1]; a constant element maps to 0.
"""
from __future__ import annotations

import os

import numpy as np

from mtlsoh.data import _read_filtered, list_batteries

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
NPZ = os.path.join(ROOT, "data", "raw", "derived", "ic_curves.npz")
_Z = None
_FILT: dict = {}


def _npz():
    global _Z
    if _Z is None:
        if not os.path.exists(NPZ):
            raise FileNotFoundError(f"{NPZ} missing: run ic_study/xjtu_raw.py")
        _Z = dict(np.load(NPZ))
    return _Z


def raw_curves(name: str, window: str) -> np.ndarray:
    """(n_csv_rows, 64) IC values of one battery, NaN rows filled with the last (else next) available curve; a record
    without any valid curve stays NaN (a test cell is then given the mean training curve and a zero curve difference
    by registry.causal_test_blocks; a training cell is refused in attach)."""
    a = _npz()[f"{name}|{window}"].astype(np.float64)
    ok = np.isfinite(a).all(1)
    if not ok.any():
        return a
    idx = np.where(ok, np.arange(len(a)), -1)
    idx = np.maximum.accumulate(idx)
    first = np.argmax(ok)
    idx[idx < 0] = first
    return a[idx]


def coverage(window: str) -> dict:
    z = _npz()
    return {k.split("|")[0]: float(np.isfinite(v).all(1).mean()) for k, v in z.items() if k.endswith("|" + window)}


def filtered_rows(name: str, normalization: str) -> np.ndarray:
    key = (name, normalization)
    if key not in _FILT:
        path = {b["name"]: b["path"] for b in list_batteries()}[name]
        df = _read_filtered(path, label_filter=(normalization != "train-stats"))
        _FILT[key] = df["cycle index"].values.astype(int)
    return _FILT[key]


def _scale(a, lo, hi):
    rng = hi - lo
    out = np.where(rng > 0, 2 * (a - lo) / np.where(rng > 0, rng, 1) - 1, 0.0)
    return out


def attach(split: dict, window: str, normalization: str) -> dict:
    """{'train_all'|'train'|'valid'|'test': (ic_x1, ic_x2)} scaled IC arrays aligned with split[...] PairSets."""
    names_train = split["train_batteries"]
    if normalization == "train-stats":
        tr = np.concatenate([raw_curves(n, window)[filtered_rows(n, normalization)] for n in names_train])
        assert np.isfinite(tr).all(), "a training battery without a valid IC curve"
        lo, hi = tr.min(0), tr.max(0)
    out = {}
    for part in ("train_all", "train", "valid", "test"):
        if part not in split:
            continue
        ps = split[part]
        x1 = np.empty((len(ps), 64))
        x2 = np.empty((len(ps), 64))
        for bi, name in enumerate(ps.names):
            sel = np.where(ps.battery == bi)[0]
            if len(sel) == 0:
                continue
            rows = filtered_rows(name, normalization)
            curves = raw_curves(name, window)
            if normalization == "train-stats":
                sc = _scale(curves, lo, hi)
            else:
                own = curves[rows]
                sc = _scale(curves, own.min(0), own.max(0))
            nxt = dict(zip(rows[:-1], rows[1:]))
            c1 = ps.cycle[sel].astype(int)
            x1[sel] = sc[c1]
            x2[sel] = sc[np.array([nxt[c] for c in c1])]
        out[part] = (x1.astype(np.float32), x2.astype(np.float32))
    return out
