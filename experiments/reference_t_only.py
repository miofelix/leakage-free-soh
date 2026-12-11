#!/usr/bin/env python
"""Training-free reference predictors that use ONLY the scaled cycle index t (no measured feature).

Under the PINN4SOH protocol every battery -- test batteries included -- is min-max scaled with statistics of its
own entire life, so its scaled cycle index is t = 2k/(N_b - 1) - 1 with N_b the battery's final cycle count
(unknown at prediction time): t encodes the fraction of life consumed, and because all XJTU cells were cycled
from SOH ~0.96 to ~0.83, t alone nearly determines SOH.  These references quantify that leakage:

  kNN25 : k-nearest-neighbour regression (k = 25) on t
  cubic : least-squares cubic polynomial in t

Both are fitted on all training pairs (train + validation x1, the data the trained models may use) and
evaluated on x1 of the test pairs, for every setting of Tables 1-3 and the one-protocol settings 'cross:A>B', under
the PINN4SOH scaling ("min-max") and the leakage-free scaling ("train-stats": t = 2k/K_max - 1 with K_max the
longest training life).

  python experiments/reference_t_only.py   -> results/reference_t_only.json
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
from sklearn.neighbors import KNeighborsRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from mtlsoh.data import BATCHES, build_split  # noqa: E402
from mtlsoh.train import metrics  # noqa: E402

SETTINGS = ([f"single:{b}" for b in BATCHES] + ["all"]
            + [f"pair:{a}+{b}" for a, b in itertools.combinations(BATCHES, 2)]
            + [f"cross:{a}>{b}" for a, b in itertools.combinations(BATCHES, 2)])


def predictors(t_tr, y_tr, t_te):
    knn = KNeighborsRegressor(n_neighbors=25).fit(t_tr[:, None], y_tr)
    coef = np.polyfit(t_tr, y_tr, 3)
    return dict(kNN25=knn.predict(t_te[:, None]), cubic=np.polyval(coef, t_te))


def main():
    out = {}
    for norm in ["min-max", "train-stats"]:
        out[norm] = {}
        for s in SETTINGS:
            sp = build_split(s, normalization=norm)
            tr, te = sp["train_all"], sp["test"]
            preds = predictors(tr.x1[:, -1].astype(np.float64), tr.y1.astype(np.float64), te.x1[:, -1].astype(np.float64))
            out[norm][s] = {k: metrics(te.y1, v) for k, v in preds.items()}
            m = out[norm][s]
            print(f"{norm:11s} {s:24s} kNN25 MAPE {100 * m['kNN25']['MAPE']:.3f}%  RMSE {100 * m['kNN25']['RMSE']:.3f}%   "
                  f"cubic MAPE {100 * m['cubic']['MAPE']:.3f}%  RMSE {100 * m['cubic']['RMSE']:.3f}%", flush=True)
    with open(os.path.join(ROOT, "results", "reference_t_only.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
