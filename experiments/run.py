#!/usr/bin/env python
"""Run (model, setting, seed) jobs and store one JSON per run under results/raw/<exp>/.

Examples
  python experiments/run.py --exp debug --model Ours --setting single:R3 --seeds 0 --verbose
  python experiments/run.py --exp table1 --model PINN --setting single:2C --seeds 0 1 2 --set lr=0.005
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import subprocess
import sys
import traceback

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))


def slug(setting: str) -> str:
    return setting.replace(":", "_").replace(">", "-to-").replace("+", "-plus-")


def _mdir(model: str, tag: str | None) -> str:
    return f"{model}@{tag}" if tag else model


def result_path(exp: str, model: str, setting: str, seed: int, tag: str | None = None) -> str:
    return os.path.join(ROOT, "results", "raw", exp, _mdir(model, tag), slug(setting), f"seed{seed}.json")


def run_dir(exp: str, model: str, setting: str, seed: int, tag: str | None = None) -> str:
    return os.path.join(ROOT, "runs", exp, _mdir(model, tag), slug(setting), f"seed{seed}")


def parse_overrides(items) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        out[k] = v
    return out


# Config keys added after some runs were made, with the value that was hard-coded before (behaviour unchanged): MLP's
# predictor dropout, PINN's dropout and Ours' predictor / H dropout, all added in 370d6ae with the previous 0.2.
LEGACY_MISSING = {("MLP", "pred_dropout"): 0.2, ("PINN", "dropout"): 0.2, ("Ours", "pred_dropout"): 0.2,
                  ("Ours", "H_dropout"): 0.2}
IGNORED_KEYS = {"threads"}   # parallelism only (launch.py --threads); on CPU it can change the last float digits


def same_value(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=0.0)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    return a == b


def config_diff(stored: dict, model: str, overrides: dict | None) -> dict:
    """{key: (stored, wanted)} where a stored run's config differs from the config the job would use now (full
    config incl. model defaults; 'threads' ignored; keys in LEGACY_MISSING may be absent from old runs)."""
    from mtlsoh.train import make_config
    want = make_config(model, overrides)
    base = "Ours" if model.startswith("Ours") else model
    diff = {}
    for k in sorted(set(want) | set(stored)):
        if k in IGNORED_KEYS:
            continue
        got = stored[k] if k in stored else LEGACY_MISSING.get((base, k), "<missing>")
        v = want.get(k, "<absent>")
        if not same_value(got, v):
            diff[k] = (got, v)
    return diff


def stale_diff(job: dict) -> dict | None:
    """None if the job has no result yet, else the config_diff of its stored result ({} = up to date)."""
    path = result_path(job["exp"], job["model"], job["setting"], job["seed"], job.get("tag"))
    if not os.path.exists(path):
        return None
    return config_diff(json.load(open(path))["config"], job["model"], job.get("overrides"))


def device_class(r: dict) -> str | None:
    """'cuda' / 'cpu' for runs that record their device, None for older runs (all older runs of the HP search and
    the tables were made by the GPU launcher)."""
    d = r.get("device")
    return str(d).split(":")[0] if d else None


@functools.lru_cache(maxsize=None)
def git_commit() -> str:
    """short HEAD commit of the code that made a run, '+dirty' if tracked files had uncommitted changes ('' outside
    a git checkout).  launch.py determines it once at launch (SOH_GIT_COMMIT, inherited by its workers): the state
    of the tree when the workers import the code, not when their first job ends."""
    if os.environ.get("SOH_GIT_COMMIT") is not None:
        return os.environ["SOH_GIT_COMMIT"]

    def git(*args):
        return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True, timeout=10).stdout.strip()
    try:
        head = git("rev-parse", "--short", "HEAD")
        return head + ("+dirty" if head and git("status", "--porcelain", "--untracked-files=no") else "")
    except Exception:  # noqa: BLE001
        return ""


def checked_runs(exp: str) -> dict:
    """{path: result} of every stored run of a table plan, checked against the plan as it is now: every run must be a
    planned job (model, tag, setting, seed) with no config_diff, and every (model, tag) must use one device class.
    Raises otherwise -- used by the analysis scripts, so that no stale, extra or mixed-device run
    reaches a table or figure."""
    import glob as _glob
    import plans
    if exp not in plans.PLANS:
        raise ValueError(f"{exp} is not a plan in plans.PLANS")
    planned = {(j["model"], j.get("tag"), j["setting"], j["seed"]): j.get("overrides") for j in plans.PLANS[exp]()}
    out, bad, devices = {}, [], {}
    for f in sorted(_glob.glob(os.path.join(ROOT, "results", "raw", exp, "*", "*", "seed*.json"))):
        r = json.load(open(f))
        k = (r["model"], r.get("tag"), r["setting"], r["seed"])
        if k not in planned:
            bad.append((f, "not in the current plan"))
            continue
        d = config_diff(r["config"], r["model"], planned[k])
        if d:
            bad.append((f, d))
            continue
        dc = device_class(r)
        if dc:
            devices.setdefault(k[:2], set()).add(dc)
        out[f] = r
    mixed = {k: sorted(v) for k, v in devices.items() if len(v) > 1}
    if bad or mixed:
        why = ([f"{len(bad)} run(s) do not match the current plan, e.g. {bad[:3]} (re-launch the plan with "
                "--replace-stale; move runs outside the plan aside)"] if bad else []) + (
            [f"runs of one configuration on different devices: {mixed} (move one device's runs aside and re-launch "
             "the plan)"] if mixed else [])
        raise RuntimeError(f"{exp}: " + "; ".join(why))
    return out


def run_job(job: dict, device: str = "cuda", verbose: bool = False, force: bool = False) -> str:
    from mtlsoh.train import fit, save_json
    tag = job.get("tag")
    path = result_path(job["exp"], job["model"], job["setting"], job["seed"], tag)
    if os.path.exists(path) and not force:
        d = stale_diff(job)
        if d:
            raise RuntimeError(f"stale result {path} (stored vs wanted config: {d}); launch.py --replace-stale moves it aside")
        return "skip"
    rd = run_dir(job["exp"], job["model"], job["setting"], job["seed"], tag) if job.get("save_preds", True) else None
    res = fit(job["model"], job["setting"], job["seed"], device=device, overrides=job.get("overrides"),
              run_dir=rd, verbose=verbose)
    import torch
    res["exp"], res["tag"] = job["exp"], tag
    res["device"], res["torch"], res["git_commit"] = str(device), torch.__version__, git_commit()
    save_json(res, path)
    t = res["test"]
    return (f"{job['exp']}|{_mdir(job['model'], tag)}|{job['setting']}|s{job['seed']}: MAPE={100 * t['MAPE']:.3f}% "
            f"RMSE={100 * t['RMSE']:.3f}% best_ep={res['best_epoch']} ({res['train_time_s']:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--setting", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value (JSON values)")
    ap.add_argument("--tag", default=None, help="config tag (results go to <model>@<tag>)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ov = parse_overrides(a.set)
    for s in a.seeds:
        job = dict(exp=a.exp, model=a.model, setting=a.setting, seed=s, overrides=ov, tag=a.tag)
        try:
            print(run_job(job, a.device, a.verbose, a.force), flush=True)
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
