#!/usr/bin/env python
"""Flatten results/raw/<exp>/**/seed*.json into compact per-experiment CSVs (tracked in git).

  python experiments/export_runs.py   -> results/runs/<exp>.csv
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import LEGACY_MISSING  # noqa: E402
CFG_KEYS = ["normalization", "lr", "batch_size", "early_stop", "patience_after_warmup", "pair_loss", "weight_decay", "lam",
            "beta", "alpha", "hidden_dim", "dropout", "init", "width", "hidden", "layers", "d_model", "dim_ff",
            "enc_dropout", "pred_dropout", "H_dropout"]
FIELDS = ["exp", "model", "tag", "setting", "seed", "device", "failed", "diverged_at", "MAE", "MAPE", "MSE", "RMSE", "R2", "best_epoch", "epochs_run",
          "best_val_mse", "train_time_s", "n_params", "n_train", "n_valid", "n_test", "energy_test_mean",
          "energy_train_mean", "energy_test_mean_paper", "energy_test_mean_paper_batch", "energy_spearman_abs_err",
          "frac_test_above_train_q99", "dagmm_rec_r2", "dagmm_n_eff", "dagmm_n_distinct", "dagmm_min_bhattacharyya",
          "dagmm_cov_eig_min", "pred_std_spearman_abs_err"] + CFG_KEYS


def main():
    out_dir = os.path.join(ROOT, "results", "runs")
    os.makedirs(out_dir, exist_ok=True)
    for exp_dir in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "*"))):
        exp = os.path.basename(exp_dir)
        rows = []
        for f in sorted(glob.glob(os.path.join(exp_dir, "*", "*", "seed*.json"))):
            r = json.load(open(f))
            c, t, e = r["config"], r["test"], r.get("energy", {})
            dg = r.get("dagmm", {}).get("train", {})
            base = "Ours" if r["model"].startswith("Ours") else r["model"]
            c = dict({k: v for (m, k), v in LEGACY_MISSING.items() if m == base}, **c)   # keys absent from old runs
            rows.append(dict(exp=exp, model=r["model"], tag=r.get("tag") or "", setting=r["setting"], seed=r["seed"],
                             device=r.get("device", ""),
                             failed=r.get("failed", False), diverged_at=r.get("history", {}).get("diverged_at", ""),
                             MAE=t["MAE"], MAPE=t["MAPE"], MSE=t["MSE"], RMSE=t["RMSE"], R2=t["R2"],
                             best_epoch=r["best_epoch"], epochs_run=r["epochs_run"], best_val_mse=r["best_val_mse"],
                             train_time_s=round(r["train_time_s"], 2), n_params=r["n_params"], n_train=r["n_train"],
                             n_valid=r["n_valid"], n_test=r["n_test"],
                             energy_test_mean=e.get("test_mean", ""), energy_train_mean=e.get("train_mean", ""),
                             energy_test_mean_paper=e.get("test_mean_paper", ""),
                             energy_test_mean_paper_batch=e.get("test_mean_paper_batch", ""),
                             energy_spearman_abs_err=e.get("spearman_abs_err", ""),
                             frac_test_above_train_q99=e.get("frac_test_above_train_q99", ""),
                             dagmm_rec_r2=dg.get("rec_r2", ""), dagmm_n_eff=dg.get("n_eff", ""),
                             dagmm_n_distinct=dg.get("n_distinct", ""),
                             dagmm_min_bhattacharyya=dg.get("min_bhattacharyya", ""),
                             dagmm_cov_eig_min=min(dg["cov_eig_min"]) if dg.get("cov_eig_min") else "",
                             pred_std_spearman_abs_err=r.get("pred_std", {}).get("spearman_abs_err", ""),
                             **{k: c.get(k, "") for k in CFG_KEYS}))
        if rows:
            with open(os.path.join(out_dir, f"{exp}.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)
            print(f"{exp}: {len(rows)} runs")


if __name__ == "__main__":
    main()
