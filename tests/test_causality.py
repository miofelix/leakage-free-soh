"""Causality of the test inputs: the reference of a test row uses only the records up to that row.

  python -m pytest -q tests/test_causality.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in ("src", "experiments", "ic_study"):
    sys.path.insert(0, os.path.join(ROOT, p))

import causal_ref  # noqa: E402

HAVE_DATA = (os.path.isdir(os.path.join(ROOT, "data", "XJTU"))
             and os.path.exists(os.path.join(ROOT, "data", "raw", "derived", "ic_curves.npz")))


def test_reference_rows_ignore_later_records():
    """every rule: changing every record after row k leaves the reference rows and the reference of rows <= k
    unchanged, and no reference row lies after the row it serves"""
    rng = np.random.default_rng(0)
    n, k = 60, 25
    rows = np.arange(n) * 2 + 3                       # recorded rows with finite statistics, in record order
    f = rng.normal(size=(n, 16))
    g = f.copy()
    g[k + 1:] += rng.normal(scale=50.0, size=(n - k - 1, 16))
    for rule in causal_ref.RULES:
        a = causal_ref.reference_rows(rule, ("synthetic-a", rule), rows, f, rows)
        b = causal_ref.reference_rows(rule, ("synthetic-b", rule), rows, g, rows)
        for c in rows[:k + 1]:
            ra, rb = a[int(c)], b[int(c)]
            assert np.array_equal(ra, rb) and np.all(ra <= c) and 0 < len(ra) <= causal_ref.N_REF
            ia, ib = np.searchsorted(rows, ra), np.searchsorted(rows, rb)
            assert np.array_equal(causal_ref.aggregate(rule, f[ia]), causal_ref.aggregate(rule, g[ib]))
        assert all(np.all(a[int(c)] <= c) for c in rows)


@pytest.mark.skipif(not HAVE_DATA, reason="run scripts/get_data.sh and ic_study/xjtu_raw.py")
def test_test_cell_inputs_ignore_later_records():
    """XJTU, all-dataset split, leakage-free scaling: perturbing the statistics and curves recorded after row k of a
    test cell leaves the reference differences of its rows <= k unchanged (and changes later ones)"""
    import icdata
    import registry
    from mtlsoh.data import build_split
    norm, window = "train-stats", "w38"
    sp = build_split("all", normalization=norm)
    ps = sp["test"]
    ics = icdata.attach({p: sp[p] for p in ("train_all", "test", "train_batteries")}, window, norm)
    b = dict(f16=(ps.x1[:, :16], ps.x2[:, :16]), ic=ics["test"])
    want = dict(b, df16=b["f16"], dic=b["ic"])
    args = (ps, norm, window, sp["train_batteries"], ics["train_all"][0].mean(0))
    before = registry.causal_test_blocks(want, *args)
    bi = int(np.argmax(np.bincount(ps.battery)))       # the test cell with the most pairs
    name = ps.names[bi]
    idx = np.where(ps.battery == bi)[0]
    cyc = ps.cycle[idx].astype(int)
    k = int(cyc[len(cyc) // 2])
    key = (name, window)
    rows, f16raw, cur, first = registry._record(name, window)
    f2, c2 = f16raw.copy(), cur.copy()
    f2[rows > k] *= 1.5
    c2[k + 1:] *= 1.5
    registry._REC[key] = (rows, f2, c2, first)
    causal_ref._ONLINE.pop(name, None)
    try:
        after = registry.causal_test_blocks(want, *args)
    finally:
        registry._REC[key] = (rows, f16raw, cur, first)
        causal_ref._ONLINE.pop(name, None)
    early, late = idx[cyc <= k], idx[cyc > k]
    for part in ("df16", "dic"):
        assert np.array_equal(before[part][0][early], after[part][0][early]), part
        assert not np.allclose(before[part][0][late], after[part][0][late]), part
    other = np.where(ps.battery != bi)[0]
    for part in ("df16", "dic"):
        assert np.array_equal(before[part][0][other], after[part][0][other]), part


def test_forward_curves_before_the_first_measured_curve():
    """a record replayed before its first measured curve has none (the first row is the record length, so every row
    takes the mean training curve and a zero curve difference); from that curve on, the curves are filled forward
    only, and rows after the replayed charge are unknown"""
    a = np.arange(5 * 4, dtype=float).reshape(5, 4)
    a[[0, 2]] = np.nan                                   # rows 0 and 2 without a curve, row 1 is the first one
    cur, first = causal_ref.forward_curves(a, upto=0)
    assert first == len(a) and np.isnan(cur).all()
    cur, first = causal_ref.forward_curves(a, upto=2)
    assert first == 1 and np.isnan(cur[0]).all() and np.array_equal(cur[2], a[1]) and np.isnan(cur[3:]).all()
    full, first_full = causal_ref.forward_curves(a)
    assert first_full == 1 and np.array_equal(full[:3][1:], cur[1:3]) and np.array_equal(full[4], a[4])
    cur, first = causal_ref.forward_curves(np.full((3, 4), np.nan))
    assert first == 3 and np.isnan(cur).all()


@pytest.mark.skipif(not HAVE_DATA, reason="run scripts/get_data.sh and ic_study/xjtu_raw.py")
def test_first_charge_replay():
    """XJTU Satellite battery 8, a test cell of the all-dataset split, has no valid curve in its first charge (CSV
    row 0).  Replaying its record up to the end of charge c, with the later records unknown
    (registry.causal_test_blocks(upto=c)), gives its scored rows <= c the inputs that the full record gives them (the
    statistics, the curve and their reference differences), before (c = 0) and after (c >= 1) its first valid curve
    arrives, and no input to its later rows; row 0 takes the mean training curve and a zero curve
    difference, row 1 (the first curve, its own reference) a zero curve difference.  The statistics and the cycle
    index of a row are its own, scaled with training statistics, so a fitted estimator gives the replayed rows the
    predictions of the full record."""
    import icdata
    import registry
    from mtlsoh.data import build_split
    norm, window = "train-stats", "w38"
    sp = build_split("all", normalization=norm)
    ps = sp["test"]
    ics = icdata.attach({p: sp[p] for p in ("train_all", "test", "train_batteries")}, window, norm)
    b = dict(f16=(ps.x1[:, :16], ps.x2[:, :16]), ic=ics["test"])
    want = dict(b, df16=b["f16"], dic=b["ic"])
    ic_mean = ics["train_all"][0].mean(0)
    args = (ps, norm, window, sp["train_batteries"], ic_mean)
    full = registry.causal_test_blocks(want, *args)
    name = "Sim_satellite_battery-8"
    bi = ps.names.index(name)
    idx = np.where(ps.battery == bi)[0]
    cyc = ps.cycle[idx].astype(int)
    assert cyc[0] == 0 and registry._record(name, window)[3] == 1
    assert np.allclose(full["ic"][0][idx[0]], ic_mean) and not full["dic"][0][idx[0]].any()
    assert not full["dic"][0][idx[1]].any() and np.abs(full["dic"][0][idx[2:20]]).sum(1).min() > 0
    for c in (0, 1, 2, 9, 10, 11, 100):
        rep = registry.causal_test_blocks(want, *args, upto=c)
        known, later = idx[cyc <= c], idx[cyc > c]
        for part in ("f16", "ic", "dic", "df16"):
            assert np.array_equal(rep[part][0][known], full[part][0][known]), (c, part)
            assert np.isnan(rep[part][0][later]).all(), (c, part)
            nxt_known = idx[:-1][cyc[1:] <= c]          # x2 of a pair = x1 of the next pair
            assert np.array_equal(rep[part][1][nxt_known], full[part][1][nxt_known]), (c, part)
