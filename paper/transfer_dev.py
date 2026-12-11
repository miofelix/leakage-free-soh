#!/usr/bin/env python
"""Second-round dev selection with a transfer criterion (paper, Section 'Model selection').

Why: the first selection (paper/hybrid_dev.py) scored the candidates on the seven in-distribution dev settings only.
In the first test round, the selected network (ICPINN-dh) and PI-MTL extrapolated badly in the cross-protocol pairs of
the leakage-free protocol (test cells living longer than every training cell; charge currents absent from training),
while the gradient-boosted trees did not.  This second round was introduced after that observation; it uses the dev
batteries only, and it is reported as such.

Criterion, fixed before any of its runs: S = 1/2 * ID + 1/2 * TR, where
  ID = mean over the 7 in-distribution dev settings (run_ic.DEV_SETTINGS; ic_study/runs/icpdev{_lf}),
  TR = mean over the 15 cross-protocol pairs evaluated on the dev batteries (run_ic.DEV_PAIR_SETTINGS: train on the
       two protocols' training batteries minus their dev batteries, test on the dev batteries of the other four
       protocols; ic_study/runs/icdpair{_lf}),
of the MAPE (%) of a candidate's prediction (3 seeds; rows aligned by (battery, cycle)).
Candidates: the four networks of the first selection (ICReg-d, ICPINN-d, ICReg-dh, ICPINN-dh) at their in-distribution
dev-selected hyper-parameters (unchanged), each as
  ens          seed ensemble (mean of the 3 seeds)
  ens_clip     seed ensemble with the inputs clipped to the training range (ic_study/clip_infer.py)
  hybrid       0.5 * ens + 0.5 * GBR on the same inputs (weight fixed in advance)
  hybrid_clip  0.5 * ens_clip + 0.5 * GBR
and the gradient-boosted trees alone on either input set (gbr).  The proposed estimator is the candidate with the
lowest leakage-free S; it is applied unchanged to both protocols ('single' = mean over seeds of the single-run MAPE is
printed for reference only).

  python paper/transfer_dev.py [--prot lf pp] -> paper/results/transfer_dev.json
  SRIC_CAUSAL_TEST=0 python paper/transfer_dev.py --tag archived -> paper/results/transfer_dev_archived.json: the
      round as run, with the earlier reference (trees: SRIC_CAUSAL_TEST=0 python paper/gbr_baselines.py --dev
      --tag archived, and the same with --dev-pairs; clipped inputs of the four networks: python ic_study/clip_infer.py
      --exps icpdev icdpair icpdev_lf icdpair_lf --models ICReg-d ICPINN-d ICReg-dh ICPINN-dh)
In the default run (all four networks) the leakage-free winner, the selection of the article, is written only if all
18 candidates are scored; otherwise the script stops and names the missing runs or clipped predictions. A run with
--networks scores only the networks named and marks its entry "complete": false. Under the per-battery scaling
only ICPINN-dh was run, for reference; its entry is marked "complete": false.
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
sys.path.insert(0, os.path.join(ROOT, "ic_study"))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "ic_study"))
import causal_ref  # noqa: E402  (test cells' causal reference: ic_study/causal_infer.py)
from run_ic import DEV_PAIR_SETTINGS, DEV_SETTINGS, slug  # noqa: E402

NORM = {"lf": "train-stats", "pp": "min-max"}
SFX = {"lf": "_lf", "pp": ""}
NETWORKS = {"ICReg-d": "SRIC", "ICPINN-d": "SRIC", "ICReg-dh": "SRICcv", "ICPINN-dh": "SRICcv"}
FORMS = ("single", "ens", "ens_clip", "hybrid", "hybrid_clip")


def mape(y, p):
    return 100 * float(np.mean(np.abs(p - y) / np.abs(y)))


def deep(exp, model, setting):
    """(keys, y, P [3, n], Pclip [3, n] or None) of the 3 seeds of one setting, or None if incomplete"""
    d = glob.glob(os.path.join(ROOT, "ic_study", "runs", exp, f"{model}@*", slug(setting)))
    if len(d) != 1:
        return None
    files = sorted(glob.glob(os.path.join(d[0], "seed*", causal_ref.pred_name(model))))
    if len(files) != 3:
        return None
    D = [np.load(f) for f in files]
    keys = [(str(D[0]["names"][b]), int(c)) for b, c in zip(D[0]["battery"], D[0]["cycle"])]
    P = np.stack([x["y_pred"].astype(np.float64) for x in D])
    cf = [os.path.join(os.path.dirname(f), causal_ref.pred_name(model, "pred_clip.npz")) for f in files]
    Pc = np.stack([np.load(f)["y_pred"].astype(np.float64) for f in cf]) if all(map(os.path.exists, cf)) else None
    return keys, D[0]["y_true"].astype(np.float64), P, Pc


def gbr_pred(g, setting, inp, keys):
    gg = g[setting][inp]
    gm = {(gg["names"][b], int(c)): p for b, c, p in zip(gg["battery"], gg["cycle"], gg["pred"])}
    return np.array([gm[k] for k in keys])


def score_network(prot, model, gdev, gpair):
    """{form: {"ID": .., "TR": .., "S": ..}} or None if a run is missing"""
    out = {f: {} for f in FORMS + ("gbr",)}
    for part, exp, settings, g in (("ID", f"icpdev{SFX[prot]}", DEV_SETTINGS, gdev),
                                   ("TR", f"icdpair{SFX[prot]}", DEV_PAIR_SETTINGS, gpair)):
        per = {f: [] for f in out}
        for s in settings:
            r = deep(exp, model, s)
            if r is None or r[3] is None:
                print(f"  {prot} {model} {s}: runs or clipped predictions missing")
                return None
            keys, y, P, Pc = r
            pg = gbr_pred(g, s, NETWORKS[model], keys)
            ens, ensc = P.mean(0), Pc.mean(0)
            per["single"].append(float(np.mean([mape(y, p) for p in P])))
            per["ens"].append(mape(y, ens))
            per["ens_clip"].append(mape(y, ensc))
            per["hybrid"].append(mape(y, 0.5 * ens + 0.5 * pg))
            per["hybrid_clip"].append(mape(y, 0.5 * ensc + 0.5 * pg))
            per["gbr"].append(mape(y, pg))
        for f in out:
            out[f][part] = float(np.mean(per[f]))
            out[f][part + "_per_setting"] = dict(zip(settings, per[f]))
    for f in out:
        out[f]["S"] = 0.5 * out[f]["ID"] + 0.5 * out[f]["TR"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prot", nargs="+", default=["lf", "pp"])
    ap.add_argument("--networks", nargs="+", default=list(NETWORKS))
    ap.add_argument("--tag", default="", help="archived: the selection as run, with the earlier non-causal "
                    "reference of the evaluated cells (trees: gbr_baselines.py --tag archived; networks: "
                    "SRIC_CAUSAL_TEST=0)")
    a = ap.parse_args()
    gdev = json.load(open(os.path.join(HERE, "results", "raw", f"gbr_dev{('_' + a.tag if a.tag else '')}_pred.json")))
    gpair = json.load(open(os.path.join(HERE, "results", "raw", f"gbr_dpair{('_' + a.tag if a.tag else '')}_pred.json")))
    path = os.path.join(HERE, "results", f"transfer_dev{('_' + a.tag if a.tag else '')}.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for prot in a.prot:
        cands = {}
        for m in a.networks:
            r = score_network(prot, m, gdev[NORM[prot]], gpair[NORM[prot]])
            if r is None:
                continue
            res.setdefault(prot, {})[m] = r
            for f in ("ens", "ens_clip", "hybrid", "hybrid_clip"):
                cands[f"{m}|{f}"] = r[f]["S"]
            cands[f"GBR:{NETWORKS[m]}|gbr"] = r["gbr"]["S"]
            print(f"{prot} {m:10s} " + "  ".join(f"{f} ID {r[f]['ID']:.3f} TR {r[f]['TR']:.3f} S {r[f]['S']:.3f}"
                                                 for f in FORMS + ("gbr",)))
        expected = 4 * len(a.networks) + len({NETWORKS[m] for m in a.networks})   # 18 with all four networks
        if prot == "lf" and len(cands) < expected:
            sys.exit(f"{prot}: {len(cands)} of {expected} candidates scored; no winner written. Missing runs or "
                     "clipped predictions are listed above (clipped: ic_study/clip_infer.py for the archived "
                     "reference, ic_study/causal_infer.py for the causal one)")
        if cands:
            best = min(cands, key=cands.get)
            res.setdefault("selected", {})[prot] = dict(candidate=best, S=cands[best], complete=len(cands) == 5 * len(NETWORKS)
                                                        - (len(NETWORKS) - len(set(NETWORKS.values()))))
            print(prot, "lowest S:", best, round(cands[best], 3), "of", len(cands), "candidates")
    json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
