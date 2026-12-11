#!/usr/bin/env python
"""Dev-split comparison of the final predictors built on one selected deep model (paper, Section 'Model selection').

For a deep model M (dev-selected configuration, re-run on the 7 dev settings with predictions saved: run_ic.py --exp
icpdev / icpdev_lf, seeds 0-2) and the gradient-boosting regressor on the same inputs (paper/gbr_baselines.py --dev):
  single   mean over the seeds of the single-run dev MAPE (the selection score of every model)
  ens      MAPE of the seed-averaged prediction (the deployed form: a seed ensemble)
  gbr      MAPE of the GBR prediction (deterministic)
  hybrid   MAPE of 0.5 * ens + 0.5 * gbr (weight fixed in advance, not tuned)
Dev score = mean over the 7 dev settings.  Rows are aligned by (battery, cycle).

  python paper/hybrid_dev.py --model ICPINN-dh --gbr-input SRICcv [--prot lf pp] -> paper/results/hybrid_dev.json
  SRIC_CAUSAL_TEST=0 python paper/hybrid_dev.py --model ICPINN-dh --gbr-input SRICcv --tag archived
      -> paper/results/hybrid_dev_archived.json: the round as run, with the earlier, non-causal reference of the
      evaluated cells (trees: SRIC_CAUSAL_TEST=0 python paper/gbr_baselines.py --dev --tag archived)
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
from run_ic import DEV_SETTINGS, slug  # noqa: E402

NORM = {"lf": "train-stats", "pp": "min-max"}
SFX = {"lf": "_lf", "pp": ""}


def mape(y, p):
    return 100 * float(np.mean(np.abs(p - y) / np.abs(y)))


def deep_preds(prot, model, setting):
    d = glob.glob(os.path.join(ROOT, "ic_study", "runs", f"icpdev{SFX[prot]}", f"{model}@*", slug(setting)))
    if len(d) != 1:
        return None
    files = sorted(glob.glob(os.path.join(d[0], "seed*", causal_ref.pred_name(model))))
    if len(files) != 3:
        return None
    D = [np.load(f) for f in files]
    keys = [(str(D[0]["names"][b]), int(c)) for b, c in zip(D[0]["battery"], D[0]["cycle"])]
    return keys, D[0]["y_true"].astype(np.float64), np.stack([x["y_pred"].astype(np.float64) for x in D])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gbr-input", required=True)
    ap.add_argument("--prot", nargs="+", default=["lf", "pp"])
    ap.add_argument("--tag", default="", help="archived: the selection as run, with the earlier non-causal "
                    "reference of the evaluated cells (trees: gbr_baselines.py --tag archived; networks: "
                    "SRIC_CAUSAL_TEST=0)")
    a = ap.parse_args()
    g = json.load(open(os.path.join(HERE, "results", "raw", f"gbr_dev{('_' + a.tag if a.tag else '')}_pred.json")))
    path = os.path.join(HERE, "results", f"hybrid_dev{('_' + a.tag if a.tag else '')}.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    for prot in a.prot:
        per = {}
        for s in DEV_SETTINGS:
            dp = deep_preds(prot, a.model, s)
            if dp is None:
                print(prot, s, "deep predictions missing")
                break
            keys, y, P = dp
            gg = g[NORM[prot]][s][a.gbr_input]
            gmap = {(gg["names"][b], int(c)): p for b, c, p in zip(gg["battery"], gg["cycle"], gg["pred"])}
            pg = np.array([gmap[k] for k in keys])
            ens = P.mean(0)
            per[s] = dict(single=float(np.mean([mape(y, p) for p in P])), ens=mape(y, ens), gbr=mape(y, pg),
                          hybrid=mape(y, 0.5 * ens + 0.5 * pg))
        else:
            score = {k: float(np.mean([per[s][k] for s in DEV_SETTINGS])) for k in ("single", "ens", "gbr", "hybrid")}
            out[f"{prot}|{a.model}|{a.gbr_input}"] = dict(score=score, per_setting=per)
            print(prot, a.model, a.gbr_input, {k: round(v, 3) for k, v in score.items()})
            for s in DEV_SETTINGS:
                print("   ", s, {k: round(v, 3) for k, v in per[s].items()})
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
