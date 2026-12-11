"""TJU alignment of PINN4SOH's feature rows with the raw cycles (ext_study/ext_raw.py): the discharge capacity of every
row identifies exactly one raw cycle of its cell, so the IC curve depends on the label only through the identity of
the cycle.  The recorded summary is checked always; with the raw TJU records present, two cells are recomputed."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SUMMARY = os.path.join(ROOT, "ext_study", "results", "tju_alignment.json")
RAW = os.path.join(ROOT, "data", "raw", "tju_hf", "extracted")
CSV = os.path.join(ROOT, "external", "PINN4SOH", "data", "TJU data")
NPZ = os.path.join(ROOT, "data", "raw", "derived", "ext_ic_curves.npz")


def test_recorded_alignment_is_unique():
    s = json.load(open(SUMMARY))
    assert sum(b["cells"] for b in s.values()) == 130
    assert sum(b["rows"] for b in s.values()) == 57465
    for b in s.values():
        assert b["rows_several_matches"] == 0 and b["rows_one_match"] == b["rows"]


@pytest.mark.skipif(not (os.path.isdir(RAW) and os.path.isdir(CSV)), reason="raw TJU records not present")
def test_alignment_recomputed_on_two_cells():
    sys.path.insert(0, os.path.join(ROOT, "ext_study"))
    import ext_raw
    for batch in ext_raw.BATCHES[:2]:
        fname = sorted(os.listdir(os.path.join(CSV, batch)))[0]
        _, _, n_cand, cyc, _, _ = ext_raw.check((batch, fname))
        assert (n_cand == 1).all() and np.all(np.diff(cyc) > 0)


@pytest.mark.skipif(not (os.path.isdir(RAW) and os.path.exists(NPZ)),
                    reason="raw TJU records or curves not present")
def test_curves_from_the_cycle_map_without_capacity():
    """with the row -> cycle map, the curves of a cell of each batch are recomputed from the charges alone (discharge capacity
    not read) and equal the curves of the capacity-matched extraction"""
    sys.path.insert(0, os.path.join(ROOT, "ext_study"))
    import ext_raw
    mapping = json.load(open(os.path.join(ROOT, "ext_study", "results", "tju_row_cycle.json")))
    curves = np.load(NPZ)
    for batch in ext_raw.BATCHES:
        fname = sorted(f for f in os.listdir(os.path.join(RAW, batch)) if f.endswith(".csv"))[0]
        key = f"TJU|{batch}|{fname[:-4]}"
        arr = ext_raw.curves_from_map(batch, fname, mapping[key])
        assert np.array_equal(arr.astype(np.float32), curves[key], equal_nan=True)
