#!/usr/bin/env python
"""Check of the fresh-run sequence: a new run made by run_ic.py ends with the files that summarize_ic.py scores,
equal to the archived ones.

One archived run (default: ictest_lf, SRIC-PINN (reduced) = ICPINN-dh at its selected learning rate, all-dataset
fixed split, seed 0, trained on the CPU like the archived run) is retrained by run_ic.worker into a temporary root;
run_ic.py makes the run with the archived test construction (pred.npz) and then calls causal_infer.one_setting, which
reloads the checkpoint, checks pred.npz and writes pred_causal.npz / pred_causal_clip.npz.  The fresh files are
compared with the archived run's: identical predictions mean that summarize_ic.py gives the same summary.

  CUDA_VISIBLE_DEVICES="" python ic_study/check_fresh_run.py [--exp ictest_lf --model ICPINN-dh --setting all --seed 0]
      -> ic_study/results/check_fresh_run.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="ictest_lf")
    ap.add_argument("--model", default="ICPINN-dh")
    ap.add_argument("--setting", default="all")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import causal_infer
    import run_ic
    job = [j for j in run_ic.plan(a.exp, [a.model]) if j["setting"] == a.setting and j["seed"] == a.seed]
    assert len(job) == 1, job
    job = job[0]
    _, arch_dir = run_ic.paths(job)
    tmp = tempfile.mkdtemp(prefix="fresh_run_")
    try:
        run_ic.HERE = causal_infer.HERE = tmp            # results and runs of the fresh run go to the temporary root
        res_path, run_dir = run_ic.paths(job)
        log = os.path.join(tmp, "log.txt")
        run_ic.worker(None, [job], log, run_ic.git_commit())
        assert os.path.exists(res_path), open(log).read()
        out = dict(job={k: job[k] for k in ("exp", "model", "tag", "setting", "seed")}, files={})
        for f in ("pred.npz", "pred_causal.npz", "pred_causal_clip.npz"):
            new, old = np.load(os.path.join(run_dir, f)), np.load(os.path.join(arch_dir, f))
            for k in ("y_true", "battery", "cycle"):
                assert np.array_equal(new[k], old[k]), (f, k)
            d = np.abs(new["y_pred"].astype(np.float64) - old["y_pred"].astype(np.float64))
            y = old["y_true"].astype(np.float64)
            assert d.max() <= 2e-4, (f, float(d.max()))       # the tolerance of causal_infer's check
            out["files"][f] = dict(max_abs_diff=float(d.max()), n=len(d),
                                   mape_fresh=float(100 * np.mean(np.abs(new["y_pred"] - y) / y)),
                                   mape_archived=float(100 * np.mean(np.abs(old["y_pred"] - y) / y)))
        out["fresh_json_mape"] = 100 * json.load(open(res_path))["test"]["MAPE"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    json.dump(out, open(os.path.join(HERE, "results", "check_fresh_run.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
