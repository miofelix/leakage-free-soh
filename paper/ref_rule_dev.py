#!/usr/bin/env python
"""Selection, on the dev cells only, of the causal reference rule of a test cell.

The archived inputs built a test cell's early-life reference from the first 10 rows kept by the whole-life 3-sigma
filter, so later measurements chose the reference rows.  ic_study/registry.causal_test_blocks builds it from what has
been recorded by each row, by one of three rules declared before the selection
(the supplementary material, 'Reference rule of the test cells'):
  first10  mean of the first 10 recorded cycles;
  online   mean of the first 10 cycles kept by the 3-sigma rule applied to the cycles recorded so far;
  median   element-wise median of the first 10 recorded cycles.
Criterion: S = (ID + TR) / 2 of SRIC-GBR (the selected estimator) under the leakage-free protocol, ID = mean dev MAPE
over the 7 in-distribution dev settings, TR = mean MAPE over the 15 cross-protocol pairs evaluated on the dev cells
(the definitions of paper/transfer_dev.py); the lowest S decides for both protocols.  The archived construction is
scored for reference.  Training cells keep their inputs (their whole record is history).

  OMP_NUM_THREADS=1 python paper/ref_rule_dev.py -> paper/results/ref_rule_dev.json
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RULES = {"archived": dict(SRIC_CAUSAL_TEST="0"), "first10": dict(SRIC_REF_RULE="first10"),
         "online": dict(SRIC_REF_RULE="online"), "median": dict(SRIC_REF_RULE="median")}
INPUTS = ["SRIC", "SRICcv"]


def run(rule):
    """ID and TR of the trees under one rule, in a fresh interpreter (the rule is read when registry is imported)"""
    code = f"""
import json, os, sys
sys.path.insert(0, {os.path.join(ROOT, 'paper')!r}); sys.path.insert(0, {os.path.join(ROOT, 'ic_study')!r})
sys.path.insert(0, {os.path.join(ROOT, 'src')!r})
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import gbr_baselines as g
from run_ic import DEV_PAIR_SETTINGS, DEV_SETTINGS
out = {{}}
jobs = [(n, s, {INPUTS!r}) for n in ("train-stats", "min-max") for s in DEV_SETTINGS + DEV_PAIR_SETTINGS]
with ProcessPoolExecutor(int(os.environ.get("NW", 24))) as ex:
    res = {{(n, s): o for n, s, o in ex.map(g.job, jobs)}}
for n in ("train-stats", "min-max"):
    out[n] = {{}}
    for inp in {INPUTS!r}:
        ID = float(np.mean([res[(n, s)][inp]["MAPE"] for s in DEV_SETTINGS]))
        TR = float(np.mean([res[(n, s)][inp]["MAPE"] for s in DEV_PAIR_SETTINGS]))
        out[n][inp] = dict(ID=ID, TR=TR, S=0.5 * ID + 0.5 * TR)
print(json.dumps(out))
"""
    env = dict(os.environ, **RULES[rule])
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    res = {rule: run(rule) for rule in RULES}
    causal = [r for r in RULES if r != "archived"]
    best = min(causal, key=lambda r: res[r]["train-stats"]["SRIC"]["S"])
    res["selected"] = best
    json.dump(res, open(os.path.join(HERE, "results", "ref_rule_dev.json"), "w"), indent=1)
    for rule in RULES:
        print(rule, {n: {i: {k: round(v, 3) for k, v in d.items()} for i, d in res[rule][n].items()}
                     for n in ("train-stats", "min-max")})
    print("selected (lowest leakage-free S of SRIC-GBR among the causal rules):", best)


if __name__ == "__main__":
    main()
