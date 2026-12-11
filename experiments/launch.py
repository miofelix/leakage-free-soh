#!/usr/bin/env python
"""Run an experiment plan on all GPUs (several worker processes per GPU, one job queue).

  python experiments/launch.py --plan table1 [--workers-per-gpu 6] [--gpus 0 1 2 3]
Plans are defined in experiments/plans.py.  Finished runs (existing JSON) are skipped, so a plan can be
re-launched after an interruption.  A finished run whose stored config differs from the config the plan would
use now (e.g. after a new hyper-parameter selection or a changed default) is "stale": the launcher lists the stale
runs and exits with status 1, or with --replace-stale moves them to results/stale/<time>/ (and their run
directories to runs/_stale/<time>/) and re-runs them.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))


def worker(device: str, q, log_q):
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch  # noqa: F401  (import inside the spawned process)
    from run import run_job
    while True:
        job = q.get()
        if job is None:
            break
        try:
            msg = run_job(job, device=device)
        except Exception as e:  # keep the worker alive
            msg = f"FAILED {job}: {e!r}\n{traceback.format_exc()}"
        log_q.put(msg)


def _check(job):
    from run import stale_diff
    return stale_diff(job)


def move_stale(stale, stamp):
    """move stale result JSONs (and their run directories) aside, keeping the relative layout"""
    import shutil
    from run import ROOT, result_path, run_dir
    for j, _ in stale:
        src = result_path(j["exp"], j["model"], j["setting"], j["seed"], j.get("tag"))
        rel = os.path.relpath(src, os.path.join(ROOT, "results", "raw"))
        dst = os.path.join(ROOT, "results", "stale", stamp, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)
        rd = run_dir(j["exp"], j["model"], j["setting"], j["seed"], j.get("tag"))
        if os.path.isdir(rd):
            dst = os.path.join(ROOT, "runs", "_stale", stamp, os.path.relpath(rd, os.path.join(ROOT, "runs")))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(rd, dst)


def main():
    from plans import PLANS
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", nargs="+", required=True)
    ap.add_argument("--gpus", type=int, nargs="*", default=None)
    ap.add_argument("--workers-per-gpu", type=int, default=6)
    ap.add_argument("--cpu-procs", type=int, default=0, help="run on CPU with this many processes instead of GPUs")
    ap.add_argument("--threads", type=int, default=None, help="torch threads per job (overrides the config)")
    ap.add_argument("--replace-stale", action="store_true",
                    help="move finished runs whose config differs from the plan aside and re-run them")
    a = ap.parse_args()
    jobs = []
    for p in a.plan:
        jobs += PLANS[p]()
    if a.threads is not None:
        jobs = [dict(j, overrides=dict(j.get("overrides") or {}, threads=a.threads)) for j in jobs]
    with mp.get_context("spawn").Pool(min(32, os.cpu_count() or 1)) as pool:      # stored-config check of finished runs
        diffs = pool.map(_check, jobs, chunksize=64)
    todo = [j for j, d in zip(jobs, diffs) if d is None]
    stale = [(j, d) for j, d in zip(jobs, diffs) if d]
    if stale:
        for j, d in stale[:20]:
            print(f"STALE {j['exp']}|{j['model']}@{j.get('tag')}|{j['setting']}|s{j['seed']}: stored vs planned {d}")
        print(f"{len(stale)} finished run(s) were made with a different configuration than the plan's", flush=True)
        if not a.replace_stale:
            sys.exit("stale results: re-run with --replace-stale to move them aside and re-run them")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        move_stale(stale, stamp)
        print(f"moved to results/stale/{stamp}/ (and runs/_stale/{stamp}/)", flush=True)
        todo += [j for j, _ in stale]
    # longest jobs first (Ours variants, then all-protocol / pair settings) for better load balancing
    todo.sort(key=lambda j: (not j["model"].startswith("Ours"), not (j["setting"].endswith("all") or "pair:" in j["setting"])))
    print(f"{len(jobs)} jobs in plan(s) {a.plan}; {len(todo)} to run ({len(stale)} of them stale)", flush=True)
    if not todo:
        return
    if a.cpu_procs:
        devices = ["cpu"] * a.cpu_procs
    else:
        import torch
        gpus = a.gpus if a.gpus else list(range(torch.cuda.device_count()))
        devices = [f"cuda:{g}" for g in gpus for _ in range(a.workers_per_gpu)]
    from run import git_commit
    os.environ["SOH_GIT_COMMIT"] = git_commit()      # provenance of every run of this launch (inherited by the workers)
    ctx = mp.get_context("spawn")
    q, log_q = ctx.Queue(), ctx.Queue()
    for j in todo:
        q.put(j)
    for _ in devices:
        q.put(None)
    procs = []
    for dev in devices:
        p = ctx.Process(target=worker, args=(dev, q, log_q), daemon=False)
        p.start()
        procs.append(p)
    t0, done, failed = time.time(), 0, 0
    while done < len(todo):
        msg = log_q.get()
        done += 1
        failed += msg.startswith("FAILED")
        el = time.time() - t0
        print(f"[{done}/{len(todo)} {el / 60:.1f}min eta {el / done * (len(todo) - done) / 60:.1f}min] {msg}", flush=True)
    for p in procs:
        p.join()
    print("all done" + (f" ({failed} FAILED jobs: re-run the plan to retry them)" if failed else ""), flush=True)
    if failed:
        sys.exit(1)   # stops scripts/run_all.sh (set -e) before select_hp / the tables use incomplete results


if __name__ == "__main__":
    main()
