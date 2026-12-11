#!/usr/bin/env python
"""Inference of saved runs with the causal reference of the test cells.

The archived runs built every battery's early-life reference from the first 10 rows kept by the whole-life 3-sigma
filter, test batteries included, and back-filled a missing first curve.  Training batteries are history, so their
inputs (and the trained weights) stay; the test batteries' inputs are rebuilt causally by
registry.causal_test_blocks with registry.REF_RULE (selected on dev cells, paper/ref_rule_dev.py).  For every run
with a checkpoint (runs/<exp>/<model>@<tag>/<setting>/seed<k>/model.pt) the archived test prediction is recomputed
and checked against pred.npz, then the causal prediction is written next to it as pred_causal.npz and, with the
inputs clipped to the training range (as ic_study/clip_infer.py), as pred_causal_clip.npz (same fields; rows,
labels and order unchanged).  A model with a DAGMM (PI-MTL + reference differences) also gets the test energy of
the inputs it was given: the mixture is refitted on the training pairs as in mtlsoh.train.fit, the archived energy is
checked against energy_test of pred.npz, and the energy of the causal (clipped) inputs replaces it.
registry.CAUSAL_TEST is restored on return, also after an exception (run_ic.py calls one_setting after each new
run).

  CUDA_VISIBLE_DEVICES="" python ic_study/causal_infer.py --exps ictest_lf iccv_lf ... --models ICPINN-dh ... [--workers 32]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)


def savez_atomic(path, **arrays):
    """np.savez_compressed to a .part file of this process, then rename into place: an interrupted write never leaves
    a truncated archive at `path`, so run_ic.done(), which checks the final paths, sees the run as incomplete"""
    tmp = f"{path}.{os.getpid()}.part"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def one_setting(args):
    """(exp, model@tag, setting slug, force[, seeds]): the runs of one setting, or only its runs `seeds` (e.g.
    ("seed3",)); run_ic.worker passes the seed of its job, so parallel workers never write the same run"""
    exp, mtag, slug, force = args[:4]
    seeds = args[4] if len(args) > 4 else None
    import torch
    torch.set_num_threads(1)
    import registry
    from clip_infer import clip_rows
    from mtlsoh import train
    registry.register()
    model = mtag.split("@")[0]
    out, old_split, new_split = [], None, None
    flag = registry.CAUSAL_TEST
    try:
        for raw in sorted(glob.glob(os.path.join(HERE, "raw", exp, mtag, slug, "seed*.json"))):
            seed = os.path.basename(raw)[:-5]
            if seeds is not None and seed not in seeds:
                continue
            run_dir = os.path.join(HERE, "runs", exp, mtag, slug, seed)
            dst, dst_clip = os.path.join(run_dir, "pred_causal.npz"), os.path.join(run_dir, "pred_causal_clip.npz")
            saved = os.path.exists(dst) and os.path.exists(dst_clip)
            if not os.path.exists(os.path.join(run_dir, "model.pt")) or (saved and not force):
                continue
            r = json.load(open(raw))
            cfg = r["config"]
            if old_split is None:
                spec = (model, r["setting"], cfg["normalization"], cfg.get("window", "w38"))
                registry.CAUSAL_TEST = False
                old_split = registry.build_model_split(*spec)
                registry.CAUSAL_TEST = True
                new_split = registry.build_model_split(*spec)
                assert np.array_equal(old_split["test"].y1, new_split["test"].y1)
                assert np.array_equal(old_split["train_all"].x1, new_split["train_all"].x1)
                x_old = torch.as_tensor(old_split["test"].x1, dtype=torch.float32)
                x_new = torch.as_tensor(new_split["test"].x1, dtype=torch.float32)
                xcl = clip_rows(new_split["test"].x1, new_split["train_all"])
                frac = float(np.mean(np.any(new_split["test"].x1 != xcl, axis=1)))
                changed = float(np.mean(np.any(np.abs(new_split["test"].x1 - old_split["test"].x1) > 1e-6, axis=1)))
                x_cl = torch.as_tensor(xcl, dtype=torch.float32)
            net = train.build_model(cfg)
            net.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu"))
            net.eval()
            old = np.load(os.path.join(run_dir, "pred.npz"))
            p0 = train.predict(net, x_old).numpy()
            assert np.allclose(p0, old["y_pred"], atol=2e-4, rtol=0), (run_dir, float(np.abs(p0 - old["y_pred"]).max()))
            keep = {k: old[k] for k in old.files if k not in ("y_pred",)}
            e_new = e_cl = None
            if "energy_test" in old.files:
                with torch.no_grad():
                    net.fit_gmm(torch.as_tensor(new_split["train"].x1, dtype=torch.float32),
                                eps=cfg.get("gmm_eps", 1e-6))
                    e0 = net.energy(x_old).numpy()
                    assert np.allclose(e0, old["energy_test"], rtol=1e-3, atol=1e-3), \
                        (run_dir, float(np.abs(e0 - old["energy_test"]).max()))
                    e_new, e_cl = net.energy(x_new).numpy(), net.energy(x_cl).numpy()
            savez_atomic(dst, **dict(keep, **({} if e_new is None else {"energy_test": e_new})),
                         y_pred=train.predict(net, x_new).numpy(), rows_changed=changed)
            savez_atomic(dst_clip, **dict(keep, **({} if e_cl is None else {"energy_test": e_cl})),
                         y_pred=train.predict(net, x_cl).numpy(), rows_clipped=frac, rows_changed=changed)
            out.append(run_dir)
    finally:
        registry.CAUSAL_TEST = flag             # restored also after a failure (run_ic.worker continues)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    jobs = []
    for exp in a.exps:
        for m in a.models:
            for d in sorted(glob.glob(os.path.join(HERE, "raw", exp, f"{m}@*", "*"))):
                jobs.append((exp, os.path.basename(os.path.dirname(d)), os.path.basename(d), a.force))
    n = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(one_setting, jobs):
            n += len(res)
    print(f"causal inference: {n} runs written ({len(jobs)} settings)")


if __name__ == "__main__":
    main()
