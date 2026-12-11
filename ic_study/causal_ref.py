"""Causal early-life reference of a test cell, shared by XJTU (ic_study/registry.py) and TJU (ext_study/ext_data.py).

A cell's reference is built from what a battery management system has recorded by each row.  Three rules, declared
before the selection, were compared on the XJTU dev cells only (paper/ref_rule_dev.py); 'online' was selected:
  first10  mean of the first N_REF recorded rows (finite statistics);
  online   mean of the first N_REF rows kept by the 3-sigma rule of PINN4SOH (per statistic, mean +- 3 SD with
           ddof 1, features only) applied to the rows recorded so far: the whole-life row filter made causal;
  median   element-wise median of the first N_REF recorded rows.
"""
from __future__ import annotations

import os

import numpy as np

N_REF = 10
RULES = ("first10", "online", "median")
CAUSAL_TEST = os.environ.get("SRIC_CAUSAL_TEST", "1") != "0"     # SRIC_CAUSAL_TEST=0: the archived construction
REF_RULE = os.environ.get("SRIC_REF_RULE", "online")             # selected on the XJTU dev cells
# SRIC_CAUSAL_TRAIN=1 (sensitivity): the training cells' reference is built with the
# same causal rule as the test cells', instead of the mean of their first N_REF training rows (XJTU only)
CAUSAL_TRAIN = os.environ.get("SRIC_CAUSAL_TRAIN", "0") == "1"
_ONLINE: dict = {}


def online_rows(key, rows, f16raw) -> dict:
    """{recorded row c: the first N_REF rows kept by the 3-sigma rule applied to the rows recorded up to c}"""
    if key not in _ONLINE:
        out = {}
        for k in range(len(rows)):
            m = f16raw[:k + 1]
            if k + 1 >= 2:
                mu, sd = m.mean(0), m.std(0, ddof=1)
                keep = ~(((mu - 3 * sd) > m) | ((mu + 3 * sd) < m)).any(1)
            else:
                keep = np.ones(k + 1, bool)
            out[int(rows[k])] = rows[:k + 1][keep][:N_REF]
        _ONLINE[key] = out
    return _ONLINE[key]


def reference_rows(rule, key, rows, f16raw, seq) -> dict:
    """{row c of seq: its reference rows} under `rule` (rows = the recorded rows with finite statistics, in order)"""
    assert rule in RULES, rule
    if rule == "online":
        o = online_rows(key, rows, f16raw)
        return {int(c): o[int(c)] for c in seq}
    first = rows[:N_REF]
    return {int(c): first[first <= c] for c in seq}


def forward_curves(a, upto=None):
    """(curves of every CSV row filled forward only, NaN before the first measured curve; that first row) from the
    rows <= upto of a record (all rows if None: a battery management system at the end of charge `upto`).  Without a
    measured curve by then the first row is len(a), so every row takes the mean training curve and a zero curve
    difference (the first-charge fallback); rows after `upto` are NaN"""
    ok = np.isfinite(a).all(1)
    if upto is not None:
        ok[upto + 1:] = False
    idx = np.maximum.accumulate(np.where(ok, np.arange(len(a)), -1))
    cur = np.where((idx >= 0)[:, None], a[np.maximum(idx, 0)], np.nan)
    if upto is not None:
        cur[upto + 1:] = np.nan
    return cur, (int(np.argmax(ok)) if ok.any() else len(a))


def aggregate(rule, a):
    return np.median(a, 0) if rule == "median" else a.mean(0)


# models with reference-differenced inputs, whose test predictions were recomputed with the causal reference
# (ic_study/causal_infer.py: pred_causal.npz, pred_causal_clip.npz next to the archived pred.npz, pred_clip.npz)
CAUSAL_MODELS = ("ICPINN-dh", "ICPINN-d", "ICReg-dh", "ICReg-d", "Ours-d", "PINN-d")


def pred_name(model: str, fname: str = "pred.npz") -> str:
    """the prediction file of a run of `model` to score: the causal one for CAUSAL_MODELS (unless SRIC_CAUSAL_TEST=0)"""
    if CAUSAL_TEST and model.split("@")[0] in CAUSAL_MODELS:
        return {"pred.npz": "pred_causal.npz", "pred_clip.npz": "pred_causal_clip.npz"}[fname]
    return fname
