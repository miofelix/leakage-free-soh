#!/usr/bin/env python
"""Network runs on the external datasets: PI-MTL ('Ours') and PINN4SOH ('PINN') on the 17 inputs (ext_study/PROTOCOL.md),
and with --models Transformer the Transformer of the reproduction, the most accurate reproduced network in the XJTU
battery-level CV, selected and run in the same way (leakage-free evaluation only).

Each run is mtlsoh.train.fit on the split of ext_data.build_split (same pairs, 80/20 train/validation partition of
the training pairs, early stopping on the validation MSE).  Configuration: the XJTU dev selection of the protocol
(experiments/plans.selected_overrides; 'main' for pp, 'lf' for lf) with the learning rate (and its warm-up and final
values) multiplied by a factor f.  Phase 'dev': f in LR_FACTORS on the dev setting of every group, 3 seeds.  Phase
'test': per (model, protocol, group) the factor with the lowest mean dev MAPE (ties to f = 1), on the fixed split
(5 seeds), the battery-level CV and the transfer settings (3 seeds).

  python ext_study/ext_nets.py --phase dev|test [--gpus 0 1 2 3 4 5] [--workers-per-gpu 4]
      -> ext_study/runs/<model>/<prot>/<setting>/f<factor>/seed<k>/{result.json, pred.npz}   (not tracked)
  python ext_study/ext_nets.py --select  -> ext_study/results/nets_lr_selection.json (from the dev runs)
Phase 'frozen': the dev cells of a group contain cells of every condition, so the retuned learning rate of the
transfer settings has seen labels of the left-out condition.  The networks are therefore also run on the
leakage-free transfer settings of the groups whose selected factor is not 1 with the XJTU learning rate unchanged
(f = 1; no TJU label used for any choice), 3 seeds.
Grid extension (post-hoc sensitivity): PI-MTL and PINN4SOH selected the lowest factor, 0.2, on the NCA and NCM
groups.  Phase 'ext-dev' adds the factor 0.04 (EXT_FACTOR) for these four model-group pairs on the dev setting
(3 seeds); --select-ext picks the lowest mean dev MAPE over {0.04, 0.2, 1, 5} (ties to the protocol's choice)
-> results/nets_lr_extension.json, without changing the protocol's selection; phase 'ext-test' runs the fixed split,
the CV and the transfer settings at 0.04 for the pairs whose extended choice is 0.04.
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
RUNS = os.path.join(HERE, "runs")
MODELS = ["Ours", "PINN"]
PROTS = ["lf"]      # the leakage-free evaluation of the article (ext_data.py also implements "pp")
LR_FACTORS = [0.2, 1.0, 5.0]
SEEDS = {"dev": [0, 1, 2], "fixed": [0, 1, 2, 3, 4], "cv": [0, 1, 2], "transfer": [0, 1, 2]}
SELECTION = os.path.join(HERE, "results", "nets_lr_selection.json")
EXTENSION = os.path.join(HERE, "results", "nets_lr_extension.json")
EXT_FACTOR = 0.04
EXT_PAIRS = [("Ours", "TJU-NCA"), ("Ours", "TJU-NCM"), ("PINN", "TJU-NCA"), ("PINN", "TJU-NCM")]


def slug(setting: str) -> str:
    return setting.replace(":", "__").replace("/", "_")


def run_dir(model, prot, setting, f, seed):
    return os.path.join(RUNS, model, prot, slug(setting), f"f{f:g}", f"seed{seed}")


def overrides(model, prot, f):
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    from plans import selected_overrides
    ov = dict(selected_overrides(model, "main" if prot == "pp" else "lf"))
    ov.pop("normalization", None)                 # the split is built by ext_data with the protocol's scaling
    for k in ("lr", "warmup_lr", "final_lr"):
        if k in ov:
            ov[k] = ov[k] * f
    return ov


def dev_jobs(models=MODELS, prots=PROTS):
    import ext_data as D
    return [(m, p, s, f, k) for m in models for p in prots for s in D.settings("dev") for f in LR_FACTORS
            for k in SEEDS["dev"]]


def select(models=MODELS, prots=PROTS):
    """lowest mean dev MAPE over the 3 seeds per (model, protocol, group); ties -> f = 1 (merged into the file)"""
    import ext_data as D
    out = json.load(open(SELECTION)) if os.path.exists(SELECTION) else {}
    for m in models:
        for p in prots:
            for s in D.settings("dev"):
                g = s.split(":")[1]
                scores = {}
                for f in LR_FACTORS:
                    vals = []
                    for k in SEEDS["dev"]:
                        fp = os.path.join(run_dir(m, p, s, f, k), "result.json")
                        if os.path.exists(fp):
                            r = json.load(open(fp))
                            vals.append(r["test"]["MAPE"] if not r.get("failed") else np.inf)
                    scores[f] = float(np.mean(vals)) if len(vals) == len(SEEDS["dev"]) else None
                if any(v is None for v in scores.values()):
                    raise RuntimeError(f"dev runs incomplete for {m} {p} {g}: {scores}")
                best = min(LR_FACTORS, key=lambda f: (scores[f], f != 1.0))
                out[f"{m}|{p}|{g}"] = dict(factor=best, dev_mape=scores)
    os.makedirs(os.path.dirname(SELECTION), exist_ok=True)
    json.dump(out, open(SELECTION, "w"), indent=1)
    for k, v in out.items():
        print(k, v)
    return out


def test_jobs(models=MODELS, prots=PROTS):
    import ext_data as D
    sel = json.load(open(SELECTION))
    jobs = []
    for m in models:
        for p in prots:
            for kind in ("fixed", "cv", "transfer"):
                for s in D.settings(kind):
                    f = sel[f"{m}|{p}|{s.split(':')[1]}"]["factor"]
                    jobs += [(m, p, s, f, k) for k in SEEDS[kind]]
    return jobs


def frozen_jobs(models=MODELS, prots=PROTS):
    import ext_data as D
    sel = json.load(open(SELECTION))
    return [(m, "lf", s, 1.0, k) for m in models for s in D.settings("transfer")
            if sel[f"{m}|lf|{s.split(':')[1]}"]["factor"] != 1.0
            for k in SEEDS["transfer"]]


def ext_dev_jobs(models=MODELS, prots=PROTS):
    return [(m, "lf", f"dev:{g}", EXT_FACTOR, k) for m, g in EXT_PAIRS for k in SEEDS["dev"]]


def select_ext():
    """lowest mean dev MAPE over the protocol's factors and EXT_FACTOR (ties to the protocol's choice)"""
    sel = json.load(open(SELECTION))
    out = {}
    for m, g in EXT_PAIRS:
        base = sel[f"{m}|lf|{g}"]
        scores = {float(f): v for f, v in base["dev_mape"].items()}
        vals = []
        for k in SEEDS["dev"]:
            r = json.load(open(os.path.join(run_dir(m, "lf", f"dev:{g}", EXT_FACTOR, k), "result.json")))
            vals.append(r["test"]["MAPE"] if not r.get("failed") else np.inf)
        scores[EXT_FACTOR] = float(np.mean(vals))
        best = min(scores, key=lambda f: (scores[f], f != base["factor"]))
        out[f"{m}|lf|{g}"] = dict(factor=best, protocol_factor=base["factor"],
                                  dev_mape={f"{f:g}": v for f, v in sorted(scores.items())})
    json.dump(out, open(EXTENSION, "w"), indent=1)
    for k, v in out.items():
        print(k, v)
    return out


def ext_test_jobs(models=MODELS, prots=PROTS):
    import ext_data as D
    ext = json.load(open(EXTENSION))
    jobs = []
    for m, g in EXT_PAIRS:
        if ext[f"{m}|lf|{g}"]["factor"] != EXT_FACTOR:
            continue
        for kind in ("fixed", "cv", "transfer"):
            jobs += [(m, "lf", s, EXT_FACTOR, k) for s in D.settings(kind) if s.split(":")[1] == g
                     for k in SEEDS[kind]]
    return jobs


def one(job, device="cuda"):
    m, p, s, f, k = job
    rd = run_dir(m, p, s, f, k)
    out = os.path.join(rd, "result.json")
    if os.path.exists(out):
        return "skip"
    import ext_data as D
    from mtlsoh.train import fit
    sp = D.build_split(s, p)
    res = fit(m, s, k, device=device, overrides=overrides(m, p, f), run_dir=rd, split=sp)
    keep = {key: res[key] for key in ("model", "setting", "seed", "n_params", "best_epoch", "epochs_run",
                                      "best_val_mse", "train_time_s", "n_train", "n_valid", "n_test", "failed",
                                      "train_batteries", "test_batteries", "test", "per_battery")}
    keep.update(prot=p, factor=f, config=res["config"])
    if "energy" in res:
        keep["energy_spearman_abs_err"] = res["energy"]["spearman_abs_err"]
    with open(out + ".tmp", "w") as fh:
        json.dump(keep, fh, default=float)
    os.replace(out + ".tmp", out)
    return "done"


def worker(gpu, q, log):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(ROOT, "src"))
    while True:
        job = q.get()
        if job is None:
            return
        t0 = time.time()
        try:
            st = one(job)
        except Exception as e:                       # noqa: BLE001  (logged; the job can be re-run)
            st = f"ERROR {type(e).__name__}: {str(e)[:200]}"
        with open(log, "a") as fh:
            fh.write(f"{time.strftime('%H:%M:%S')} gpu{gpu} {job} {st} {time.time() - t0:.0f}s\n")


def main():
    sys.path.insert(0, HERE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["dev", "test", "frozen", "ext-dev", "ext-test"])
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--select-ext", action="store_true")
    ap.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--workers-per-gpu", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these settings (e.g. a timing check)")
    ap.add_argument("--models", nargs="+", default=MODELS, help="e.g. Transformer (the most accurate reproduced "
                    "network in the XJTU battery-level CV), run like PI-MTL")
    ap.add_argument("--prots", nargs="+", default=PROTS)
    a = ap.parse_args()
    if a.select:
        return select(a.models, a.prots)
    if a.select_ext:
        return select_ext()
    jobs = {"dev": dev_jobs, "test": test_jobs, "frozen": frozen_jobs, "ext-dev": ext_dev_jobs,
            "ext-test": ext_test_jobs}[a.phase](a.models, a.prots)
    if a.only:
        jobs = [j for j in jobs if j[2] in a.only]
    jobs = [j for j in jobs if not os.path.exists(os.path.join(run_dir(*j), "result.json"))]
    jobs.sort()
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    log = os.path.join(HERE, "logs", f"nets_{a.phase}_{time.strftime('%H%M%S')}.log")
    print(f"{len(jobs)} jobs -> {log}", flush=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    for j in jobs:
        q.put(j)
    procs = []
    for g in a.gpus:
        for _ in range(a.workers_per_gpu):
            q.put(None)
            pr = ctx.Process(target=worker, args=(g, q, log))
            pr.start()
            procs.append(pr)
    for pr in procs:
        pr.join()
    print("finished", flush=True)


if __name__ == "__main__":
    main()
