#!/usr/bin/env python
"""Dev-split selection for the IC study, with the gates of the reproduction's experiments/select_hp.py.

Score of a configuration = mean over the 7 dev settings (6 single-protocol + all) of the 3-seed mean dev MAPE (%),
ties broken by the same mean of the RMSE.  A configuration with a missing, stale, failed or diverged run (non-finite
loss at some epoch) is ranked after every complete one and cannot be selected.

Checks (exit status; every problem is reported, the status is the highest one):
* stale runs: a stored run whose configuration differs from the one run_ic.plan would use now (full configuration
  incl. model defaults, experiments/run.config_diff) is listed, excluded and counted as missing;
* coverage of the planned grid (run_ic.plan): a model with a missing (or stale) planned run gets complete_grid =
  false (status 1);
* grid edges: a selected learning rate on the lowest/highest value of the model's grid, or a selected lambda on its
  highest value, is an open edge (lambda 0.01 is the declared lower limit, as Ours' lambda in the reproduction):
  the md lists the next value to add to run_ic.EXTRA (status 3);
* a model without a valid configuration: status 4.
selected_<exp>.json is rewritten on every call (except with --dry-run, which writes nothing) with one entry per model
and its flags (complete_grid, open_edges, no_valid_config); run_ic.selected() refuses a model whose entry is not
complete, valid and interior, so models can move on to the test / CV runs one by one, never on an older selection.
For reference, the same score of the reproduction's dev-selected models (results/runs/hp.csv or hp_lf.csv at
results/selected_configs*.json) is listed: same dev batteries, settings and seeds.

  python ic_study/select_ic.py --exp icdev|icdev_lf [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, HERE)
from run_ic import DAGMM_MODELS, DEFAULT_LAM, DEV_SETTINGS, LAM_LADDER, LR_LADDER, model_grid, plan  # noqa: E402

DEV = DEV_SETTINGS
SEEDS = [0, 1, 2]
CSV_KEYS = ["exp", "model", "tag", "setting", "seed", "failed", "diverged_at", "stale", "MAPE", "RMSE", "best_epoch",
            "epochs_run", "train_time_s", "n_params", "lr", "lam", "normalization", "git_commit",
            "energy_spearman_abs_err", "dagmm_rec_r2", "dagmm_n_distinct"]


def _fin(x):
    return x if (x is not None and math.isfinite(x)) else math.inf


def load(exp):
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, "raw", exp, "*", "*", "seed*.json"))):
        r = json.load(open(f))
        if not str(r["setting"]).startswith("dev:"):
            raise RuntimeError(f"{f}: non-dev setting '{r['setting']}' in a dev screening")
        h = r.get("history", {})
        cfg = r["config"]
        rows.append(dict(exp=exp, model=r["model"], tag=r["tag"], setting=r["setting"], seed=r["seed"],
                         failed=r["failed"], diverged_at=h.get("diverged_at"), config=cfg, _file=f,
                         MAPE=100 * r["test"]["MAPE"], RMSE=100 * r["test"]["RMSE"], best_epoch=r["best_epoch"],
                         epochs_run=r["epochs_run"], train_time_s=round(r["train_time_s"], 1), n_params=r["n_params"],
                         lr=cfg["lr"], lam=cfg.get("lam"), normalization=cfg["normalization"],
                         git_commit=r.get("git_commit"),
                         energy_spearman_abs_err=r.get("energy", {}).get("spearman_abs_err"),
                         dagmm_rec_r2=r.get("dagmm", {}).get("test", {}).get("rec_r2"),
                         dagmm_n_distinct=r.get("dagmm", {}).get("train", {}).get("n_distinct")))
    return rows


def _bad(r):
    return bool(r["failed"]) or r["diverged_at"] is not None or not (math.isfinite(r["MAPE"]) and
                                                                     math.isfinite(r["RMSE"]))


def coverage(exp, rows):
    """mark stale runs (stored config differs from the plan's) and return (planned {(model, tag): overrides},
    missing [(model, tag, setting, seed)], stale [(file, diff)], unplanned tags)"""
    from run import config_diff
    planned = {}
    for j in plan(exp):
        planned[(j["model"], j["tag"])] = j["overrides"]
    have, stale = set(), []
    for r in rows:
        key = (r["model"], r["tag"])
        r["stale"] = False
        if key not in planned:
            continue
        d = config_diff(r["config"], r["model"], planned[key])
        if d:
            r["stale"] = True
            stale.append((r["_file"], d))
        elif r["setting"] in DEV and r["seed"] in SEEDS:
            have.add((r["model"], r["tag"], r["setting"], r["seed"]))
    want = {(m, t, s, k) for (m, t) in planned for s in DEV for k in SEEDS}
    unplanned = sorted({(r["model"], r["tag"]) for r in rows if (r["model"], r["tag"]) not in planned})
    return planned, sorted(want - have), stale, unplanned


def score(rows):
    by = defaultdict(list)
    for r in rows:
        if not r.get("stale"):
            by[r["setting"]].append(r)
    complete = all({r["seed"] for r in by[s]} >= set(SEEDS) for s in DEV)
    bad = sum(1 for s in DEV for r in by[s] if _bad(r))
    per = {s: float(np.mean([r["MAPE"] for r in by[s]])) if by[s] else float("nan") for s in DEV}
    rm = {s: float(np.mean([r["RMSE"] for r in by[s]])) if by[s] else float("nan") for s in DEV}
    m, q = float(np.mean(list(per.values()))), float(np.mean(list(rm.values())))
    return dict(valid=complete and bad == 0 and math.isfinite(m) and math.isfinite(q), bad=bad,
                n=sum(len(v) for v in by.values()), mape=m, rmse=q, per=per,
                best_epoch=float(np.median([r["best_epoch"] for v in by.values() for r in v])) if by else float("nan"))


def edge_flags(model, lr, lam):
    """[(knob, value, side, next value or None)] of open edges of a selected configuration"""
    lrs, lams = model_grid(model)
    out = []
    if lr == min(lrs):
        nxt = [v for v in LR_LADDER["low"] if v < lr]
        out.append(("lr", lr, "lowest", nxt[0] if nxt else None))
    elif lr == max(lrs):
        nxt = [v for v in LR_LADDER["high"] if v > lr]
        out.append(("lr", lr, "highest", nxt[0] if nxt else None))
    if model in DAGMM_MODELS and lam is not None and len(lams) > 1 and lam == max(lams):
        nxt = [v for v in LAM_LADDER["high"] if v > lam]
        out.append(("lam", lam, "highest", nxt[0] if nxt else None))
    return out


def reference(exp):
    """the reproduction's dev-selected models on the same dev settings and seeds"""
    sel = json.load(open(os.path.join(ROOT, "results", "selected_configs_lf.json" if exp.endswith("_lf")
                                      else "selected_configs.json")))
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "runs", "hp_lf.csv" if exp.endswith("_lf")
                                                 else "hp.csv"))))
    out = {}
    for m, s in sel.items():
        rr = [dict(setting=r["setting"], seed=int(r["seed"]), failed=r["failed"] == "True",
                   diverged_at=r["diverged_at"] or None, MAPE=100 * float(r["MAPE"]), RMSE=100 * float(r["RMSE"]),
                   best_epoch=int(r["best_epoch"]))
              for r in rows if r["model"] == m and r["tag"] == s["tag"]]
        out[m] = score(rr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["icdev", "icdev_lf"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    import registry
    registry.register()
    rows = load(a.exp)
    planned, missing, stale, unplanned = coverage(a.exp, rows)
    out_json = os.path.join(HERE, "results", f"selected_{a.exp}.json")
    if not a.dry_run:
        with open(os.path.join(HERE, "results", f"runs_{a.exp}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_KEYS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in CSV_KEYS})
    groups = defaultdict(list)
    for r in rows:
        if (r["model"], r["tag"]) in planned:
            groups[(r["model"], r["tag"])].append(r)
    models = sorted({m for m, _ in planned})
    problems = []
    missing_by = defaultdict(int)
    for m_, _, _, _ in missing:
        missing_by[m_] += 1
    if missing:
        problems.append((1, f"{len(missing)} planned runs missing (or stale): "
                            + ", ".join(f"{k} {v}" for k, v in sorted(missing_by.items()))))
    selected = {}
    md = [f"# IC study: dev-split selection ({a.exp})", "",
          "Score = mean over the 7 dev settings of the 3-seed mean dev MAPE (%), ties broken by RMSE; configurations "
          "with a missing, stale, failed or diverged run rank after complete ones.  Edge = the selected value is the "
          "lowest/highest value tried for this model (lambda 0.01 is the declared lower limit).", "",
          f"Planned configurations: {len(planned)}; missing or stale runs: {len(missing)}; stale runs: {len(stale)}; "
          f"unplanned configurations (ignored): {len(unplanned)}.", "",
          "| model | selected | dev MAPE % | dev RMSE % | valid configs | open edges (next value) | params |",
          "|---|---|---|---|---|---|---|"]
    detail = []
    for m in models:
        tags = [t for (mm, t) in planned if mm == m]
        sc = {t: score(groups.get((m, t), [])) for t in tags}
        ranked = sorted(sc.items(), key=lambda kv: (not kv[1]["valid"], _fin(kv[1]["mape"]), _fin(kv[1]["rmse"])))
        best_tag, best = ranked[0]
        ov = planned[(m, best_tag)]
        cfg_lam = next((r["lam"] for r in groups.get((m, best_tag), [])), ov.get("lam", DEFAULT_LAM))
        flags = edge_flags(m, ov["lr"], cfg_lam if m in DAGMM_MODELS else None) if best["valid"] else []
        edge_txt = ", ".join(f"{k} {v:g} {side}" + (f" (add {nxt:g})" if nxt is not None else " (ladder end)")
                             for k, v, side, nxt in flags) or "-"
        nparams = groups[(m, best_tag)][0]["n_params"] if groups.get((m, best_tag)) else ""
        if not best["valid"]:
            if not missing_by.get(m):
                problems.append((4, f"{m}: no valid configuration"))
            selected[m] = dict(no_valid_config=True, complete_grid=not missing_by.get(m), open_edges=[])
        else:
            if flags:
                problems.append((3, f"{m}: open edge {edge_txt}"))
            selected[m] = dict(overrides={k: v for k, v in ov.items() if k != "normalization"}, tag=best_tag,
                               dev_mape=best["mape"], dev_rmse=best["rmse"], complete_grid=not missing_by.get(m),
                               open_edges=[f"{k}={v:g}" for k, v, _, _ in flags],
                               grid=dict(zip(("lr", "lam"), model_grid(m))))
        md.append(f"| {m} | `{best_tag}` | {best['mape']:.3f} | {best['rmse']:.3f} | "
                  f"{sum(v['valid'] for v in sc.values())} / {len(sc)} | {edge_txt} | {nparams} |")
        detail += [f"## {m}", "", "| rank | config | dev MAPE % | dev RMSE % | runs | failed/diverged | median best epoch | "
                   + " | ".join(s.replace('dev:', '') for s in DEV) + " |", "|---|---|---|---|---|---|---|" + "---|" * len(DEV)]
        for i, (tag, s) in enumerate(ranked, 1):
            detail.append(f"| {i} | `{tag}` | {s['mape']:.3f} | {s['rmse']:.3f} | {s['n']} | {s['bad']} | "
                          f"{s['best_epoch']:.0f} | " + " | ".join(f"{s['per'][d]:.3f}" for d in DEV) + " |")
        detail.append("")
    md += ["", "Reference: the reproduction's dev-selected models, same dev batteries, settings and seeds:", "",
           "| model | dev MAPE % | dev RMSE % | " + " | ".join(s.replace('dev:', '') for s in DEV) + " |",
           "|---|---|---|" + "---|" * len(DEV)]
    for m, s in sorted(reference(a.exp).items(), key=lambda kv: kv[1]["mape"]):
        md.append(f"| {m} | {s['mape']:.3f} | {s['rmse']:.3f} | " + " | ".join(f"{s['per'][d]:.3f}" for d in DEV) + " |")
    if stale:
        md += ["", "Stale runs (excluded):", ""] + [f"- {f}: {d}" for f, d in stale[:50]]
    md += [""] + detail
    status = max([p for p, _ in problems] + [0])
    banner = [f"STATUS {status}: " + "; ".join(t for _, t in problems)] if problems else ["STATUS 0: selection written"]
    if not a.dry_run:
        open(os.path.join(HERE, "results", f"selection_{a.exp}.md"), "w").write("\n".join(banner + [""] + md) + "\n")
        json.dump(selected, open(out_json, "w"), indent=1)
    print("\n".join(banner + md[:40]))
    sys.exit(status)


if __name__ == "__main__":
    main()
