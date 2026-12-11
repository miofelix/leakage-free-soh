#!/usr/bin/env python
"""Early stopping on cells disjoint from the training cells: sensitivity of the PI-MTL comparison.

The networks of the reproduction (and of PINN4SOH's released loader) stop early on a random 20 % of the training
cycle pairs; the first cycle of most validation pairs also occurs in a neighbouring training pair
(paper/results/es_overlap.json).  This script refits PI-MTL ('Ours', its leakage-free dev-selected configuration,
results/selected_configs_lf.json; hyper-parameters unchanged) on the first repetition of the battery-level CV
(4 folds x the 3 seeds of the archived runs = 12 fits), with early stopping on whole validation cells instead:
in every outer training fold, per protocol, round(0.2 n) (at least 1) of its n training cells, drawn with a fixed
generator per fold, form the validation set; the networks train on the pairs of the other training cells.  The
scaling (training statistics) uses all outer training cells, as in the archived runs, so that only the
early-stopping set changes.

  python paper/es_cells.py --run [--gpus 0 2 4] [--per-gpu 4]     # 12 fits -> ic_study/raw|runs/iccv_lf_valcells/
  python paper/es_cells.py --summary                                # -> paper/results/es_cells.json

Summary: per-cell MAPE (mean over the 3 seeds of the single-seed MAPE) of the 55 cells, each tested once in this
repetition, for the archived PI-MTL runs (pair split), the cell-split runs and SRIC-GBR (same folds); paired
differences with the protocol-stratified battery bootstrap of the paper (paper/make_tables.paired_cv).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "ic_study"))
sys.path.insert(0, HERE)

MODEL = "Ours"
REP = 0
FOLDS = range(4)
SEEDS = range(3)
VAL_FRAC = 0.2
EXP = "iccv_lf_valcells"
OUT = os.path.join(HERE, "results", "es_cells.json")


def config():
    sel = json.load(open(os.path.join(ROOT, "results", "selected_configs_lf.json")))[MODEL]
    return dict(sel["overrides"], normalization="train-stats"), sel["tag"]


def val_cells(train_names, rep, fold):
    """per protocol, round(VAL_FRAC n) >= 1 of its n outer-training cells, fixed generator per fold"""
    from mtlsoh.data import BATCHES
    import registry
    proto = {b["name"]: b["batch"] for b in registry.list_batteries()}
    rng = np.random.default_rng(1000 + 10 * rep + fold)
    out = []
    for b in BATCHES:
        names = sorted(n for n in train_names if proto[n] == b)
        k = max(1, int(round(VAL_FRAC * len(names))))
        out += [names[i] for i in sorted(rng.permutation(len(names))[:k])]
    return out


def build_split(rep, fold):
    """the archived cv split (registry.build_cv_split), with the validation pairs taken from whole cells"""
    import registry
    from mtlsoh.data import load_batteries_train_stats, make_pairs
    tr, te = registry.cv_folds()[(rep, fold)]
    va = val_cells(tr, rep, fold)
    paths = {b["name"]: b["path"] for b in registry.list_batteries()}
    bats = load_batteries_train_stats([paths[n] for n in tr], [paths[n] for n in tr + te])   # scaling: all of tr
    fit_names = [n for n in tr if n not in va]
    return dict(setting=f"cv:{rep}:{fold}", train=make_pairs([bats[paths[n]] for n in fit_names]),
                valid=make_pairs([bats[paths[n]] for n in va]), test=make_pairs([bats[paths[n]] for n in te]),
                train_batteries=fit_names, valid_batteries=va, test_batteries=te)


def paths(fold, seed, tag):
    rel = os.path.join(EXP, f"{MODEL}@{tag}", f"cv_{REP}_{fold}")
    return (os.path.join(ROOT, "ic_study", "raw", rel, f"seed{seed}.json"),
            os.path.join(ROOT, "ic_study", "runs", rel, f"seed{seed}"))


def worker(args):
    gpu, jobs = args
    import torch
    import registry
    from mtlsoh import train
    registry.register()
    torch.cuda.set_device(gpu)
    ov, tag = config()
    for fold, seed in jobs:
        res_path, run_dir = paths(fold, seed, tag)
        if os.path.exists(res_path):
            continue
        split = build_split(REP, fold)
        t0 = time.time()
        r = train.fit(MODEL, f"cv:{REP}:{fold}", seed, device=f"cuda:{gpu}", overrides=ov, run_dir=run_dir,
                      split=split)
        r.update(exp=EXP, tag=tag, valid_batteries=split["valid_batteries"], device=f"cuda:{gpu}",
                 torch=torch.__version__)
        train.save_json(r, res_path)
        print(f"fold {fold} seed {seed}: MAPE {100 * r['test']['MAPE']:.3f}% best epoch {r['best_epoch']} "
              f"({r['epochs_run']} run, {time.time() - t0:.0f}s)", flush=True)


def run(gpus, per_gpu):
    jobs = [(f, s) for f in FOLDS for s in SEEDS]
    slots = [g for g in gpus for _ in range(per_gpu)]
    chunks = [(slots[i], jobs[i::len(slots)]) for i in range(min(len(slots), len(jobs)))]
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(chunks)) as pool:
        pool.map(worker, chunks)


def per_cell(run_root, tag):
    """{cell: mean over seeds of the single-seed MAPE (%)}, {cell: n rows}, best epochs"""
    acc, rows, epochs = {}, {}, []
    for fold in FOLDS:
        for seed in SEEDS:
            d = np.load(os.path.join(run_root, f"{MODEL}@{tag}", f"cv_{REP}_{fold}", f"seed{seed}", "pred.npz"))
            names = [str(n) for n in d["names"]]
            ape = 100 * np.abs(d["y_pred"] - d["y_true"]) / d["y_true"]
            for i, n in enumerate(names):
                m = d["battery"] == i
                acc.setdefault(n, []).append(float(ape[m].mean()))
                rows[n] = int(m.sum())
    return {n: float(np.mean(v)) for n, v in acc.items()}, rows


def summary():
    from make_tables import paired_cv
    ov, tag = config()
    runs = os.path.join(ROOT, "ic_study", "runs")
    new, rows_new = per_cell(os.path.join(runs, EXP), tag)
    old, rows_old = per_cell(os.path.join(runs, "iccv_lf"), tag)
    assert rows_new == rows_old and len(new) == 55, "different scored rows"
    g = json.load(open(os.path.join(HERE, "results", "gbr_baselines.json")))["train-stats"]
    gbr = {}
    for fold in FOLDS:
        for n, (sa, k) in g[f"cv:{REP}:{fold}"]["SRIC"]["per_battery"].items():
            assert rows_new[n] == k, (n, k, rows_new[n])
            gbr[n] = 100 * sa / k
    meta = []
    for fold in FOLDS:
        for seed in SEEDS:
            rn = json.load(open(paths(fold, seed, tag)[0]))
            ro = json.load(open(os.path.join(ROOT, "ic_study", "raw", "iccv_lf", f"{MODEL}@{tag}", f"cv_{REP}_{fold}",
                                             f"seed{seed}.json")))
            meta.append(dict(fold=fold, seed=seed, valid_batteries=rn["valid_batteries"],
                             n_train_pairs=rn["n_train"], n_valid_pairs=rn["n_valid"],
                             best_epoch_cells=rn["best_epoch"], best_epoch_pairs=ro["best_epoch"],
                             epochs_run_cells=rn["epochs_run"], epochs_run_pairs=ro["epochs_run"],
                             train_time_s=rn["train_time_s"], mape_cells=100 * rn["test"]["MAPE"],
                             mape_pairs=100 * ro["test"]["MAPE"]))
    cell_mean = lambda d: float(np.mean(list(d.values())))
    out = dict(
        description=__doc__.split("\n\n")[0],
        model=MODEL, tag=tag, repetition=REP, seeds=list(SEEDS), val_frac=VAL_FRAC,
        per_cell_mape=dict(pimtl_pair_split=cell_mean(old), pimtl_cell_split=cell_mean(new), sric_gbr=cell_mean(gbr)),
        fold_mape=dict(pimtl_pair_split=float(np.mean([m["mape_pairs"] for m in meta])),
                       pimtl_cell_split=float(np.mean([m["mape_cells"] for m in meta]))),
        cell_split_minus_pair_split=paired_cv(new, old),
        sric_gbr_minus_pimtl_cell_split=paired_cv(gbr, new),
        sric_gbr_minus_pimtl_pair_split=paired_cv(gbr, old),
        best_epoch=dict(cells_median=float(np.median([m["best_epoch_cells"] for m in meta])),
                        pairs_median=float(np.median([m["best_epoch_pairs"] for m in meta]))),
        train_time_s_total=float(sum(m["train_time_s"] for m in meta)),
        runs=meta, per_cell=dict(pimtl_pair_split=old, pimtl_cell_split=new, sric_gbr=gbr))
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("per_cell_mape", "fold_mape", "cell_split_minus_pair_split",
                                          "sric_gbr_minus_pimtl_cell_split", "sric_gbr_minus_pimtl_pair_split",
                                          "best_epoch", "train_time_s_total")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--gpus", nargs="+", type=int, default=[0, 2, 4])
    ap.add_argument("--per-gpu", type=int, default=4)
    a = ap.parse_args()
    if a.run:
        run(a.gpus, a.per_gpu)
    if a.summary:
        summary()
