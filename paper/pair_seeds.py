#!/usr/bin/env python
"""Seed variability of the reproduced networks in the 15 cross-protocol pairs (leakage-free evaluation).

For every pair and reproduced network: the test MAPE (%) of each seed's single run (pooled over the test rows of the
pair, as in Table S12), their mean, and the MAPE of the seed ensemble (mean estimate over the seeds), from the run
files of ic_study/raw/icpair_lf and the summary ic_study/results/summary_icpair_lf.json.  The trees are deterministic
(one fit; Table S12).

  python paper/pair_seeds.py -> paper/results/pair_seeds_lf.csv
"""
from __future__ import annotations

import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
MODELS = [("MLP", "MLP"), ("CNN", "CNN"), ("LSTM", "LSTM"), ("Transformer", "Transformer"), ("PINN", "PINN4SOH"),
          ("Ours", "PI-MTL")]


def main():
    summ = json.load(open(os.path.join(ROOT, "ic_study", "results", "summary_icpair_lf.json")))
    rows = []
    for key, name in MODELS:
        dirs = glob.glob(os.path.join(ROOT, "ic_study", "raw", "icpair_lf", f"{key}@*"))
        assert len(dirs) == 1, (key, dirs)
        ppb = summ[key]["all"]["per_pair_battery"]
        for pair, pb in ppb.items():
            sub = pair.replace("pair:", "pair_").replace("+", "-plus-")
            files = sorted(glob.glob(os.path.join(dirs[0], sub, "seed*.json")))
            runs = [json.load(open(f)) for f in files]
            assert runs and all(not r["failed"] for r in runs), (key, pair)
            seeds = [100 * r["test"]["MAPE"] for r in runs]
            n = sum(v["n"] for v in pb.values())
            single = sum(v["single"] * v["n"] for v in pb.values()) / n
            ens = sum(v["ens"] * v["n"] for v in pb.values()) / n
            assert abs(single - sum(seeds) / len(seeds)) < 1e-6, (key, pair, single, seeds)
            rows.append(dict(pair=pair[5:].replace("satellite", "Satellite"), model=name,
                             **{f"seed{r['seed']}": f"{s:.2f}" for r, s in zip(runs, seeds)},
                             mean=f"{single:.2f}", ensemble=f"{ens:.2f}"))
    out = os.path.join(HERE, "results", "pair_seeds_lf.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["pair", "model", "seed0", "seed1", "seed2", "mean", "ensemble"])
        w.writeheader()
        w.writerows(rows)
    print("written", out, len(rows), "rows")


if __name__ == "__main__":
    main()
