#!/usr/bin/env python
"""Plans and multi-GPU launcher of the IC study (networks on IC inputs).

Experiments (results: ic_study/raw/<exp>/<model>@<tag>/<setting>/seed<k>.json; checkpoints and test predictions:
ic_study/runs/..., neither tracked; compact CSV: ic_study/results/runs_<exp>.csv):
  icdev / icdev_lf    dev-split screening (the reproduction's 7 dev settings x 3 seeds; test batteries unused) under
                      the paper's per-battery scaling / the leakage-free training-statistics scaling;
                      learning rate in {2e-3, 5e-3, 1e-2, 2e-2, 5e-2} (+ 0.1 for PINN-d, whose base model selected
                      0.05; warm-up lr/5, final lr/50, as in the reproduction); grids are extended by select_ic.py's
                      edge rule (EXTRA) until every optimum is interior or at a declared limit, as in the reproduction
  ictest / ictest_lf  10 seeds x (all-dataset + six single-protocol settings) at each model's dev-selected
                      configuration (written by select_ic.py to ic_study/results/selected_<exp>.json)
  icpdev / icdpair    the selected configuration of a model on the 7 dev settings / on the 15 cross-protocol pairs
                      evaluated on the dev batteries ('dev:pair:A+B': train on A+B's training batteries minus their dev
                      batteries, test on the dev batteries of the other four protocols), 3 seeds, predictions saved
  iccv / iccv_lf      battery-level cross-validation of the all-dataset setting (4 folds x 3 repetitions, folds of
                      registry.cv_folds) x 3 seeds, dev-selected study models and the reproduction's dev-selected
                      models (results/selected_configs*.json)

  python ic_study/run_ic.py --exp icdev [--gpus 0 1 2 3 4 5] [--workers-per-gpu 10] [--models ...]
                            [--only MODEL[:TAG_PATTERN] ...]   (a subset of the plan, e.g. 'ICReg-d:lr0.01')

Test inputs: every run is made as the archived runs were, with the archived construction
of the test cells' reference (registry.CAUSAL_TEST = False), so its result json and pred.npz are comparable with
theirs; training never sees a test cell, so the weights do not depend on it.  For a model with reference
differences (causal_ref.CAUSAL_MODELS) the causal test predictions are then written next to pred.npz by
causal_infer.one_setting (pred_causal.npz, pred_causal_clip.npz), which checks pred.npz against the reloaded
checkpoint first; summarize_ic.py scores those.  ic_study/check_fresh_run.py verifies this sequence on one run.
A restart skips a job only when its result json and, where required, both causal prediction files exist (done());
a saved run without them gets them from its checkpoint; each worker writes only the run of its
job, so parallel workers never write the same archive (tests/test_restart.py).  A worker logs a failed fit or causal
inference and goes on; after the workers have joined, the launcher lists every job of the launch still without its
outputs and exits with status 1 (finish()).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

BATCHES = ["2C", "3C", "R2.5", "R3", "RW", "satellite"]
DEV_SETTINGS = [f"dev:single:{b}" for b in BATCHES] + ["dev:all"]
TEST_SETTINGS = ["all"] + [f"single:{b}" for b in BATCHES]
CV_SETTINGS = [f"cv:{r}:{f}" for r in range(3) for f in range(4)]
PAIR_SETTINGS = [f"pair:{a}+{b}" for i, a in enumerate(BATCHES) for b in BATCHES[i + 1:]]   # Table 2 (15 pairs)
DEV_PAIR_SETTINGS = [f"dev:{s}" for s in PAIR_SETTINGS]   # transfer on the dev batteries (test batteries unused)
LRS = [2e-3, 5e-3, 1e-2, 2e-2, 5e-2]
LAMS = [0.01, 0.1]
DAGMM_MODELS: tuple = ()    # models whose dev grid also searches lambda (a DAGMM task): none of the registered ones
DEFAULT_LAM = 0.01          # registry.PINN_LOSS; also the declared lower limit of lambda (as Ours' in the reproduction)
# Grid extensions (model -> {knob: [values]}), added round by round by select_ic.py's edge rule:
#   round 0 (plan): PINN-d lr 0.1 (its base model PINN selected 0.05)
EXTRA: dict = {"PINN-d": {"lr": [1e-1]}, "ICReg-d": {"lr": [1e-3, 1e-1]}, "ICReg-dh": {"lr": [5e-4, 1e-3, 1e-1]},
               "ICPINN-d": {"lr": [1e-1]}}
# next values of an extended axis (select_ic.edge_flags): learning rates as in the reproduction's grid
LR_LADDER = {"low": [1e-3, 5e-4, 2e-4, 1e-4], "high": [1e-1, 2e-1, 5e-1, 1.0]}
LAM_LADDER = {"high": [0.3, 1.0]}


def model_grid(model):
    """(learning rates, lambdas or [None]) of a model's dev grid"""
    ext = EXTRA.get(model, {})
    lams = sorted(LAMS + ext.get("lam", [])) if model in DAGMM_MODELS else [None]
    return sorted(LRS + ext.get("lr", [])), lams
NORM = {"icdev": "min-max", "icdev_lf": "train-stats", "ictest": "min-max", "ictest_lf": "train-stats",
        "iccv": "min-max", "iccv_lf": "train-stats", "icpair": "min-max", "icpair_lf": "train-stats",
        "icpdev": "min-max", "icpdev_lf": "train-stats",   # icpdev: dev settings, selected config, predictions saved
        "icdpair": "min-max", "icdpair_lf": "train-stats"}  # icdpair: the 15 pairs on the dev batteries, likewise
REFERENCE = ["Ours", "PINN", "MLP", "CNN", "LSTM", "Transformer"]


def lr_overrides(lr):
    return dict(lr=lr, warmup_lr=lr / 5, final_lr=lr / 50)


def tag_of(ov):
    return "_".join(f"{k}{ov[k]:g}" for k in ("lr", "lam") if k in ov)


def dev_overrides(model, lr, lam, norm):
    """overrides of one dev configuration; lambda (models with a DAGMM only) is part of the configuration and of its
    tag when it differs from the default"""
    ov = dict(lr_overrides(lr), normalization=norm)
    if lam is not None and lam != DEFAULT_LAM:
        ov["lam"] = lam
    return ov


def selected(exp, models=None):
    """{model: (overrides, tag)} of the dev selection (select_ic.py) behind a test / CV experiment; every requested
    model (default: all registered) must have a complete, valid selection at an interior (or final) grid point"""
    import registry
    dev = "icdev_lf" if exp.endswith("_lf") else "icdev"
    path = os.path.join(HERE, "results", f"selected_{dev}.json")
    sel = json.load(open(path))
    out = {}
    for m in [m for m in registry.MODELS if models is None or m in models]:
        e = sel.get(m)
        assert e is not None, f"{path}: no selection for {m}"
        assert e["complete_grid"] and not e["open_edges"] and not e.get("no_valid_config"), f"{path}: {m}: {e}"
        out[m] = (e["overrides"], e["tag"])
    return out


def plan(exp, models=None):
    import registry
    jobs = []
    norm = NORM[exp]
    if exp.startswith("icdev"):
        for m in models or list(registry.MODELS):
            lrs, lams = model_grid(m)
            for lr in lrs:
                for lam in lams:
                    ov = dev_overrides(m, lr, lam, norm)
                    for s in DEV_SETTINGS:
                        for seed in range(3):
                            jobs.append(dict(exp=exp, model=m, setting=s, seed=seed, overrides=ov, tag=tag_of(ov)))
    else:
        sel = selected(exp, [m for m in models if m not in REFERENCE] if models else None)
        if models:
            sel = {m: v for m, v in sel.items() if m in models}
        settings, seeds = {"ictest": (TEST_SETTINGS, range(10)), "iccv": (CV_SETTINGS, range(3)),
                           "icpair": (PAIR_SETTINGS, range(3)), "icpdev": (DEV_SETTINGS, range(3)),
                           "icdpair": (DEV_PAIR_SETTINGS, range(3))}[exp.replace("_lf", "")]
        # the reproduction's dev-selected models on the same folds / pairs and seeds (its Table 2 runs exist only
        # under the paper's scaling, so they are re-run for icpair_lf)
        if exp.startswith("iccv") or exp == "icpair_lf":
            ref = json.load(open(os.path.join(ROOT, "results", "selected_configs_lf.json" if exp.endswith("_lf")
                                              else "selected_configs.json")))
            sel.update({m: (ref[m]["overrides"], ref[m]["tag"]) for m in REFERENCE})
        for m, (ov, tag) in sel.items():
            if models and m not in models:
                continue
            ov = dict(ov, normalization=norm)
            for s in settings:
                for seed in seeds:
                    jobs.append(dict(exp=exp, model=m, setting=s, seed=seed, overrides=ov, tag=tag))
    return jobs


def slug(s):
    return s.replace(":", "_").replace(">", "-to-").replace("+", "-plus-")


def paths(job):
    rel = os.path.join(job["exp"], f"{job['model']}@{job['tag']}", slug(job["setting"]))
    return (os.path.join(HERE, "raw", rel, f"seed{job['seed']}.json"),
            os.path.join(HERE, "runs", rel, f"seed{job['seed']}"))


def causal_missing(job):
    """True if the run needs causal test predictions (causal_ref.CAUSAL_MODELS, not a dev run) and pred_causal.npz or
    pred_causal_clip.npz is missing next to its checkpoint, as after an interruption or a failed causal_infer call
    following the result json; worker() then writes them from the saved checkpoint"""
    import causal_ref
    if job["exp"].startswith("icdev") or job["model"] not in causal_ref.CAUSAL_MODELS:
        return False
    run_dir = paths(job)[1]
    return not all(os.path.exists(os.path.join(run_dir, f)) for f in ("pred_causal.npz", "pred_causal_clip.npz"))


def done(job):
    """a job is complete when its result json exists and, where required, its causal test predictions"""
    return os.path.exists(paths(job)[0]) and not causal_missing(job)


def git_commit():
    import subprocess
    c = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                           text=True).stdout.strip()
    return c + ("+dirty" if dirty else "")


def finish(jobs, exitcodes, log=None) -> int:
    """exit status of a launch, checked after the workers have joined: 0 if every worker exited cleanly and every job
    has its required outputs (done()), 1 otherwise, with the incomplete jobs listed on stdout and in the log"""
    missing = [j for j in jobs if not done(j)]
    bad = [i for i, c in enumerate(exitcodes) if c != 0]
    if not missing and not bad:
        print(f"done: all {len(jobs)} jobs complete", flush=True)
        return 0
    lines = [f"INCOMPLETE: {len(missing)} of {len(jobs)} jobs lack their outputs"
             + (f"; workers {bad} exited with status {[exitcodes[i] for i in bad]}" if bad else "")]
    lines += [f"  {j['exp']}|{j['model']}@{j['tag']}|{j['setting']}|s{j['seed']}" for j in missing]
    print("\n".join(lines), flush=True)
    if log:
        with open(log, "a") as f:
            f.write("\n".join(lines) + "\n")
    return 1


def worker(gpu, jobs, log, commit):
    """gpu = None: CPU worker (the trainer's 4 intra-op threads); these models are small enough that a CPU run is
    several times faster than one on a shared, saturated GPU"""
    import torch
    import registry
    from mtlsoh import train
    import causal_infer
    import causal_ref
    registry.register()
    registry.CAUSAL_TEST = False        # runs as archived; causal predictions by causal_infer below (docstring)
    device = "cpu" if gpu is None else f"cuda:{gpu}"
    if gpu is not None:
        torch.cuda.set_device(gpu)
    cache = {}
    for job in jobs:
        res_path, run_dir = paths(job)
        if os.path.exists(res_path):
            if causal_missing(job):     # run saved, causal predictions missing: write them from the checkpoint
                try:
                    causal_infer.one_setting((job["exp"], f"{job['model']}@{job['tag']}", slug(job["setting"]), False,
                                             (f"seed{job['seed']}",)))
                except Exception:
                    with open(log, "a") as f:
                        f.write(f"ERROR causal_infer {job}\n{traceback.format_exc()}\n")
            continue
        try:
            cfg = train.make_config(job["model"], job["overrides"])
            key = (job["setting"], cfg["normalization"], cfg.get("window", "w38"), registry.custom_inputs(job["model"]))
            if key not in cache:
                if len(cache) > 8:
                    cache.clear()
                cache[key] = registry.build_model_split(job["model"], *key[:3])
            split = cache[key]
            t0 = time.time()
            r = train.fit(job["model"], job["setting"], job["seed"], device=device, overrides=job["overrides"],
                          run_dir=None if job["exp"].startswith("icdev") else run_dir, split=split)
            r.update(exp=job["exp"], tag=job["tag"], device=device, torch=torch.__version__, git_commit=commit)
            if job["exp"].startswith("icdev"):          # compact dev records: keep divergence flag and val curve
                h = r["history"]
                r["history"] = {k: h[k] for k in ("val_mse", "diverged_at", "error") if k in h}
            train.save_json(r, res_path)
            if not job["exp"].startswith("icdev") and job["model"] in causal_ref.CAUSAL_MODELS:
                causal_infer.one_setting((job["exp"], f"{job['model']}@{job['tag']}", slug(job["setting"]), False,
                                         (f"seed{job['seed']}",)))
            with open(log, "a") as f:
                f.write(f"{job['exp']}|{job['model']}@{job['tag']}|{job['setting']}|s{job['seed']}: "
                        f"MAPE={100 * r['test']['MAPE']:.3f}% ep={r['epochs_run']} {time.time() - t0:.0f}s\n")
        except Exception:
            with open(log, "a") as f:
                f.write(f"ERROR {job}\n{traceback.format_exc()}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(NORM))
    ap.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--workers-per-gpu", type=int, default=10)
    ap.add_argument("--cpu-workers", type=int, default=0, help="run on the CPU with this many workers instead")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--only", nargs="*", help="MODEL or MODEL:TAG_PATTERN (fnmatch); a job runs if any entry matches")
    a = ap.parse_args()
    jobs = [j for j in plan(a.exp, a.models) if not done(j)]
    if a.only:
        from fnmatch import fnmatch
        rules = [(o.split(":", 1) + ["*"])[:2] for o in a.only]
        jobs = [j for j in jobs if any(j["model"] == m and fnmatch(j["tag"], t) for m, t in rules)]
    # slow jobs first (all-dataset settings), then interleave across workers
    jobs.sort(key=lambda j: not (j["setting"] in ("all", "dev:all") or j["setting"].startswith("cv:")))
    devices = [None] * a.cpu_workers if a.cpu_workers else [a.gpus[i % len(a.gpus)]
                                                            for i in range(len(a.gpus) * a.workers_per_gpu)]
    n = len(devices)
    print(f"{a.exp}: {len(jobs)} jobs on {n} {'CPU' if a.cpu_workers else 'GPU'} workers", flush=True)
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    log = os.path.join(HERE, "logs", f"{a.exp}.log")
    commit = git_commit()
    print("code commit", commit, flush=True)
    procs = []
    for i in range(n):
        p = ctx.Process(target=worker, args=(devices[i], jobs[i::n], log, commit))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
    sys.exit(finish(jobs, [p.exitcode for p in procs], log))


if __name__ == "__main__":
    main()
