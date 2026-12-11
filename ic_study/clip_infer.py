#!/usr/bin/env python
"""Inference of saved runs with the inputs clipped to the training range ('clip' form of a network).

Every input feature of a test row (curve bins, statistics, cycle index) is limited to [min, max] of that feature over
the run's training pairs (x1 and x2 rows of train_all = the training and validation pairs).  Inside the training
domain this changes nothing; outside it, the network sees the nearest point of the training box instead of
extrapolating -- the behaviour of a tree ensemble, which predicts with the last split on every feature.  The trained
weights are unchanged (runs/<exp>/<model>@<tag>/<setting>/seed<k>/model.pt); the clipped test predictions are written
next to pred.npz as pred_clip.npz (same fields).  The unclipped prediction is recomputed and checked against pred.npz.
Like pred.npz, pred_clip.npz uses the archived construction of the test cells' reference (registry.CAUSAL_TEST =
False, restored on return, so that the unclipped prediction can be checked against pred.npz); the causal clipped
predictions are pred_causal_clip.npz (causal_infer.py).  --name writes another file (e.g. to re-check one
setting against the existing pred_clip.npz without overwriting it).

  CUDA_VISIBLE_DEVICES="" python ic_study/clip_infer.py --exps icpdev_lf icdpair_lf --models ICPINN-dh [--workers 8]
      [--only SETTING_SLUG ...] [--name pred_clip.npz]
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


def clip_rows(x, tr):
    """x clipped to the per-feature range of the training pairs tr (x1 and x2 rows)"""
    lo = np.minimum(tr.x1.min(0), tr.x2.min(0))
    hi = np.maximum(tr.x1.max(0), tr.x2.max(0))
    return np.clip(x, lo, hi)


def one_setting(args):
    """all seeds of one (exp, model@tag, setting): rebuild the split once, predict with clipped inputs"""
    exp, mtag, slug, name = args
    import torch
    torch.set_num_threads(2)
    import registry
    from mtlsoh import train
    registry.register()
    model = mtag.split("@")[0]
    out = []
    split = None
    flag, registry.CAUSAL_TEST = registry.CAUSAL_TEST, False    # the archived construction, as pred.npz
    for raw in sorted(glob.glob(os.path.join(HERE, "raw", exp, mtag, slug, "seed*.json"))):
        seed = os.path.basename(raw)[:-5]
        run_dir = os.path.join(HERE, "runs", exp, mtag, slug, seed)
        dst = os.path.join(run_dir, name)
        if os.path.exists(dst) or not os.path.exists(os.path.join(run_dir, "model.pt")):
            continue
        r = json.load(open(raw))
        cfg = r["config"]
        if split is None:
            split = registry.build_model_split(model, r["setting"], cfg["normalization"], cfg.get("window", "w38"))
            xte = torch.as_tensor(split["test"].x1, dtype=torch.float32)
            xcl = torch.as_tensor(clip_rows(split["test"].x1, split["train_all"]), dtype=torch.float32)
            frac = float(np.mean(np.any(split["test"].x1 != xcl.numpy(), axis=1)))
        net = train.build_model(cfg)
        net.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu"))
        net.eval()
        old = np.load(os.path.join(run_dir, "pred.npz"))
        p0 = train.predict(net, xte).numpy()
        assert np.allclose(p0, old["y_pred"], atol=2e-4, rtol=0), (run_dir, float(np.abs(p0 - old["y_pred"]).max()))
        p = train.predict(net, xcl).numpy()
        np.savez_compressed(dst, **{k: old[k] for k in old.files if k != "y_pred"}, y_pred=p, rows_clipped=frac)
        out.append((run_dir, frac))
    registry.CAUSAL_TEST = flag
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*", help="setting slugs (directory names) to run, e.g. all dev_all")
    ap.add_argument("--name", default="pred_clip.npz")
    a = ap.parse_args()
    jobs = []
    for exp in a.exps:
        for m in a.models:
            for d in sorted(glob.glob(os.path.join(HERE, "raw", exp, f"{m}@*", "*"))):
                if not a.only or os.path.basename(d) in a.only:
                    jobs.append((exp, os.path.basename(os.path.dirname(d)), os.path.basename(d), a.name))
    n = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(one_setting, jobs):
            n += len(res)
    print(f"clip inference: {n} runs written ({len(jobs)} settings)")


if __name__ == "__main__":
    main()
