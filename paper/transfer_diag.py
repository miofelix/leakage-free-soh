#!/usr/bin/env python
"""Where the cross-protocol transfer fails (paper, Section 'Cross-protocol transfer').

For the 15 pairs of the leakage-free protocol (and of the paper's protocol) and each model, the test rows are split by
  current  the test cell's charge current (4 A: 2C, R2.5, R3, Satellite; 6 A: 3C, RW) is / is not among the training
           protocols' currents
  life     the row's cycle index is within / beyond the largest cycle index of the training cells
and the MAPE (%) of each group is averaged over the pairs that have such rows; 'above, current unseen':
the fraction of the estimates (rows x seeds) above the label on the rows at an unseen
current, averaged over those pairs; the same per direction of the current change:
'... 4->6 A' = both training protocols at 4 A, test cells at 6 A (6 pairs), '... 6->4 A' = trained on 3C+RW, test
cells at 4 A (1 pair) (network: mean over seeds of the single-run MAPE; GBR: one fit; 'X-clip': inputs clipped to the training range, ic_study/clip_infer.py;
'HYB:X+INPUT': 0.5 * seed ensemble of X + 0.5 * GBR, the form selected in the first round).
'X+ens' = the seed ensemble of network X (mean of the seeds' predictions); 'test P' =
the MAPE of the rows of the test cells of protocol P, averaged over the 10 pairs that test P; results are merged into
the existing file (the models not passed are kept). Each model's runs are those of its dev-selected configuration
(run_dir, as ic_study/run_ic.py names them); a model without every seed of every pair stops the script before anything
is written.

  python paper/transfer_diag.py --models Ours ICPINN-dh ICPINN-dh-clip GBR:SRIC [--prot lf pp]
      -> paper/results/transfer_diag.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "ic_study"))
import causal_ref  # noqa: E402  (test cells' causal reference: ic_study/causal_infer.py)
from mtlsoh.data import list_batteries, load_battery  # noqa: E402
from run_ic import PAIR_SETTINGS, REFERENCE, selected, slug  # noqa: E402

NORM = {"lf": "train-stats", "pp": "min-max"}
SFX = {"lf": "_lf", "pp": ""}
A6 = {"3C", "RW"}


def max_train_cycle(norm):
    """{protocol: largest cycle index of its training (non-test) cells}, over the rows the protocol keeps (the
    leakage-free protocol filters on the features only, so its rows can differ; e.g. R2.5: 650 against 648)"""
    from mtlsoh.data import _read_filtered
    out = {}
    for b in list_batteries():
        if b["is_test"]:
            continue
        if norm == "min-max":
            c = load_battery(b["path"], "min-max").cycle
        else:
            c = _read_filtered(b["path"], label_filter=False)["cycle index"].values
        out[b["batch"]] = max(out.get(b["batch"], 0), int(np.max(c)))
    return out


def run_dir(prot, model, setting):
    """run directory of `model` in a protocol pair at its dev-selected configuration: the reproduced models at
    results/selected_configs_lf.json (under the per-battery scaling their Table 2 runs, runs/table2), the networks on
    the SRIC input at ic_study/results/selected_icdev*.json (ic_study/run_ic.py)"""
    if model in REFERENCE:
        if prot == "pp":
            return os.path.join(ROOT, "runs", "table2", model, slug(setting))
        tag = json.load(open(os.path.join(ROOT, "results", "selected_configs_lf.json")))[model]["tag"]
    else:
        tag = selected(f"icpair{SFX[prot]}", [model])[model][1]
    return os.path.join(ROOT, "ic_study", "runs", f"icpair{SFX[prot]}", f"{model}@{tag}", slug(setting))


def all_pairs(prot, model, gbr):
    """[(pair, preds)] of `model` in every protocol pair; a missing pair raises before anything is written"""
    out = []
    for s in PAIR_SETTINGS:
        r = preds(prot, model, s, gbr)
        if r is None:
            raise RuntimeError(f"{prot} {model}: no predictions for {s}; nothing written")
        out.append((s, r))
    return out


def preds(prot, model, setting, gbr):
    """(P [seeds, n], y, names per row, cycle) of one pair"""
    if model.endswith("+ens"):
        r = preds(prot, model[:-4], setting, gbr)
        return None if r is None else (r[0].mean(0, keepdims=True),) + tuple(r[1:])
    if model.startswith("GBR:"):
        g = gbr[setting][model[4:]]
        ref = preds(prot, "Ours", setting, gbr) or preds(prot, "ICPINN-dh", setting, gbr)
        _, y, names, cyc = ref
        gm = {(g["names"][b], int(c)): p for b, c, p in zip(g["battery"], g["cycle"], g["pred"])}
        return np.array([[gm[(n, int(c))] for n, c in zip(names, cyc)]]), y, names, cyc
    if model.startswith("HYB:"):
        net, inp = model[4:].split("+", 1)
        a, b = preds(prot, net, setting, gbr), preds(prot, "GBR:" + inp, setting, gbr)
        if a is None or b is None:
            return None
        return 0.5 * a[0].mean(0, keepdims=True) + 0.5 * b[0], a[1], a[2], a[3]   # the seed ensemble's blend
    pf = "pred.npz"
    if model.endswith("-clip"):
        model, pf = model[:-5], "pred_clip.npz"
    pf = causal_ref.pred_name(model, pf)
    d = [run_dir(prot, model, setting)]
    files = glob.glob(os.path.join(d[0], "seed*", pf))
    if not files:
        return None
    # every seed of the article's runs (pairs: 3; per-battery Table 2 runs: 10), or no diagnostic from a partial rerun
    expected = list(range(10)) if d[0].startswith(os.path.join(ROOT, "runs", "table2")) else [0, 1, 2]
    found = sorted(int(os.path.basename(os.path.dirname(f))[4:]) for f in files)
    if found != expected:
        raise RuntimeError(f"{model} {setting}: seeds {found}, expected {expected}")
    files = [os.path.join(d[0], f"seed{k}", pf) for k in expected]
    D = [np.load(f) for f in files]
    names = [str(D[0]["names"][b]) for b in D[0]["battery"]]
    return np.stack([x["y_pred"].astype(np.float64) for x in D]), D[0]["y_true"].astype(np.float64), names, D[0]["cycle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--prot", nargs="+", default=["lf"])
    a = ap.parse_args()
    proto = {b["name"]: b["batch"] for b in list_batteries()}
    path = os.path.join(HERE, "results", "transfer_diag.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    for prot in a.prot:
        mtc = max_train_cycle(NORM[prot])
        gbr = json.load(open(os.path.join(HERE, "results", "raw", "gbr_baselines_pred.json")))[NORM[prot]]
        for m in a.models:
            acc = {k: [] for k in ("all", "current seen", "current unseen", "life within", "life beyond")}
            acc.update({f"test {b}": [] for b in sorted(set(proto.values()))})
            above = []                       # fraction of the estimates above the label, rows at an unseen current
            dirs = {d: ([], []) for d in ("4->6 A", "6->4 A")}   # per direction: (MAPE, fraction above) per pair
            both = ([], [])                  # pairs whose test cells have both currents: (seen, unseen) MAPE per pair
            for s, (P, y, names, cyc) in all_pairs(prot, m, gbr):
                pa, pb = s[5:].split("+")
                cur_tr = {p in A6 for p in (pa, pb)}
                seen = np.array([(proto[n] in A6) in cur_tr for n in names])
                within = np.asarray(cyc) <= max(mtc[pa], mtc[pb])
                ape = 100 * np.abs(P - y) / y
                tp = np.array([proto[n] for n in names])
                for k, msk in (("all", np.ones(len(y), bool)), ("current seen", seen), ("current unseen", ~seen),
                               ("life within", within), ("life beyond", ~within)) + tuple(
                               (f"test {b}", tp == b) for b in sorted(set(proto.values()))):
                    if msk.any():
                        acc[k].append(float(ape[:, msk].mean(1).mean()))
                if seen.any() and (~seen).any():
                    both[0].append(float(ape[:, seen].mean(1).mean()))
                    both[1].append(float(ape[:, ~seen].mean(1).mean()))
                if (~seen).any():
                    above.append(float((P[:, ~seen] > y[~seen]).mean()))
                    d = "6->4 A" if cur_tr == {True} else "4->6 A"
                    dirs[d][0].append(float(ape[:, ~seen].mean(1).mean()))
                    dirs[d][1].append(float((P[:, ~seen] > y[~seen]).mean()))
            out.setdefault(prot, {})[m] = {k: (float(np.mean(v)), len(v)) for k, v in acc.items() if v}
            out[prot][m]["above, current unseen"] = (float(np.mean(above)), len(above))
            for d, (mp, ab) in dirs.items():
                out[prot][m][f"current unseen {d}"] = (float(np.mean(mp)), len(mp))
                out[prot][m][f"above, current unseen {d}"] = (float(np.mean(ab)), len(ab))
            if both[0]:                  # final review 7: seen and unseen current within the same pairs
                for k, v in zip(("seen", "unseen"), both):
                    out[prot][m][f"current {k}, pairs with both"] = (float(np.mean(v)), len(v))
            print(prot, f"{m:28s}", "  ".join(f"{k} {v[0]:.2f} ({v[1]})" for k, v in out[prot][m].items()))
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
