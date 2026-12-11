#!/usr/bin/env python
"""Rank hyper-parameter configurations on the battery-level dev split and write the selection.

  python experiments/select_hp.py                -> results/hp_selection.md, results/selected_configs.json
  python experiments/select_hp.py --exp hp_lf    -> results/hp_selection_lf.md, results/selected_configs_lf.json
  python experiments/select_hp.py --dry-run      -> print the ranking only (e.g. mid-search); writes nothing

Criterion: mean over the 7 dev settings (6 single-protocol + all) of the seed-averaged dev MAPE (ties broken by
RMSE).  Only results whose setting starts with 'dev:' are accepted (test batteries are never used).  A configuration
with a failed, diverged (non-finite loss at some epoch, even if an earlier checkpoint was kept) or non-finite run,
or with missing runs, is ranked after every complete one.

Checks (exit status):
* every stored run must have been made with the planned configuration (full config incl. model defaults, compared
  with run.config_diff); runs that differ are stale: listed, excluded and counted as missing;
* coverage of the planned grid (plans.hp_tag_overrides x DEV_SETTINGS x HP_SEEDS): if a planned run is missing,
  nothing is written (status 1) unless --allow-partial is given;
* grid edges: if a selected knob value lies on an extendable edge of its grid (plans.edge_status: not a natural
  bound such as dropout 0, not a declared loss-weight limit, not in plans.ACCEPTED_EDGES), the optimum may lie
  outside the grid: the md is written with the suggested one-step extension, the exit status is 3;
* a model without a valid configuration: status 4; a model whose runs mix devices (cpu / cuda): status 5.
Whenever no selection is written (except --dry-run), an existing selected_configs file is removed, so that the
table plans cannot use an older selection.  Each selected entry stores the configuration the tables will use and
the fingerprint of the grid and edge rule it was made on (plans.grid_sha); plans.selected_entry refuses a
selection made on another grid, at an open edge, or (without SOH_ALLOW_PARTIAL_SELECTION=1) on a partial grid.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import plans  # noqa: E402

N_SETTINGS = len(plans.DEV_SETTINGS)
N_SEEDS = len(plans.HP_SEEDS)


def _fin(x):
    return x if (x is not None and math.isfinite(x)) else math.inf


def load(exp):
    rows = defaultdict(lambda: defaultdict(list))  # (model, tag) -> setting -> [result]
    for f in glob.glob(os.path.join(ROOT, "results", "raw", exp, "*", "*", "seed*.json")):
        r = json.load(open(f))
        if not str(r["setting"]).startswith("dev:"):
            raise RuntimeError(f"{f}: non-dev setting '{r['setting']}' in a hyper-parameter search")
        r["_file"] = f
        rows[(r["model"], r.get("tag"))][r["setting"]].append(r)
    return rows


def _bad(r):
    t = r["test"]
    return bool(r.get("failed")) or "diverged_at" in r.get("history", {}) or not (
        math.isfinite(t["MAPE"]) and math.isfinite(t["RMSE"]))


def summarize(rows):
    out = []
    for (model, tag), per in rows.items():
        settings = sorted(per)
        n_bad = sum(_bad(r) for s in settings for r in per[s])
        n_diverged = sum("diverged_at" in r.get("history", {}) for s in settings for r in per[s])
        complete = set(settings) == set(plans.DEV_SETTINGS) and all(
            {r["seed"] for r in per[s]} >= set(plans.HP_SEEDS) for s in settings)
        mape = [np.mean([r["test"]["MAPE"] for r in per[s]]) for s in settings]
        rmse = [np.mean([r["test"]["RMSE"] for r in per[s]]) for s in settings]
        m, q = 100 * float(np.mean(mape)), 100 * float(np.mean(rmse))
        out.append(dict(model=model, tag=tag, n_settings=len(settings), n_runs=sum(len(per[s]) for s in settings),
                        complete=complete, n_bad=n_bad, n_diverged=n_diverged, mape=m, rmse=q,
                        valid=complete and n_bad == 0 and math.isfinite(m) and math.isfinite(q),
                        best_epoch_median=float(np.median([r["best_epoch"] for s in settings for r in per[s]])),
                        per_setting={s: 100 * v for s, v in zip(settings, mape)}))
    return out


def edge_flags(model, best_ov, tried):
    """[(knob, value, status, next value)] for selected knob values on an edge of their grid (status from
    plans.edge_status: 'edge' = extendable, else final)."""
    out = []
    for k, vals in tried.items():
        v = best_ov.get(k)
        if v is None:
            continue
        st, nxt = plans.edge_status(model, k, v, vals)
        if st:
            out.append((k, v, st, nxt))
    return out


def _flag_text(k, v, st, nxt):
    side = "lowest" if nxt is not None and nxt < v else "highest" if nxt is not None else "edge"
    if st == "edge":
        return f"EDGE: {k}={v:g} is the {side} value tried (extend: {k}={nxt:g})"
    return f"{k}={v:g} is a grid edge ({st})"


def coverage(exp, rows):
    """per model: planned tag -> overrides, stale runs (stored config differs from the plan's), extra runs (a setting
    or seed outside DEV_SETTINGS x HP_SEEDS; ignored), missing (tag, setting, seed) runs (stale ones count as
    missing) and unplanned tags (ignored)."""
    from run import config_diff
    cov = {}
    for model in plans.MAIN_MODELS:
        planned = plans.hp_tag_overrides(exp, model)
        have, stale, extra = set(), [], []
        for (m, t), per in rows.items():
            if m != model or t not in planned:
                continue
            for s, rs in per.items():
                keep = []
                for r in rs:
                    if s not in plans.DEV_SETTINGS or r["seed"] not in plans.HP_SEEDS:
                        extra.append(r["_file"])
                        continue
                    d = config_diff(r["config"], model, planned[t])
                    if d:
                        stale.append((r["_file"], d))
                    else:
                        keep.append(r)
                        have.add((t, s, r["seed"]))
                per[s] = keep
        want = {(t, s, k) for t in planned for s in plans.DEV_SETTINGS for k in plans.HP_SEEDS}
        cov[model] = dict(planned=planned, missing=sorted(want - have), stale_runs=stale, extra_runs=extra,
                          unplanned=sorted({t for (m, t) in rows if m == model and t not in planned}))
    return cov


def _axes_lines(model, exp):
    """grid axes of a model with the EXTRA values marked (*)"""
    if exp != "hp":
        lrs = sorted(plans.model_lrs(model) + plans.EXTRA_LF_LRS.get(model, []))
        ext = set(plans.EXTRA.get(model, {}).get("lr", [])) | set(plans.EXTRA_LF_LRS.get(model, []))
        return [f"lr: " + ", ".join(f"{v:g}{'*' if v in ext else ''}" for v in lrs) + " (other overrides fixed at the main selection)"]
    ext = plans.EXTRA.get(model, {})
    out = ["lr: " + ", ".join(f"{v:g}{'*' if v in ext.get('lr', []) else ''}" for v in plans.model_lrs(model))]
    for k, vals in plans.knob_values(model).items():
        out.append(f"{k}: " + ", ".join(f"{v:g}{'*' if v in ext.get(k, []) else ''}" for v in vals))
    if model in plans.DROPOUT_VARIANTS:
        out.append("dropout variant: " + ", ".join(f"'{t or '(default)'}' {ov or ''}" for t, ov in plans.DROPOUT_VARIANTS[model].items()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="hp", choices=["hp", "hp_lf"])
    ap.add_argument("--dry-run", action="store_true", help="print the ranking, write nothing")
    ap.add_argument("--allow-partial", action="store_true", help="write the selection even if planned runs are missing")
    a = ap.parse_args()
    from mtlsoh.train import make_config
    from run import device_class
    suffix = "" if a.exp == "hp" else "_lf"
    out_json = os.path.join(ROOT, "results", f"selected_configs{suffix}.json")

    def fail(msg, status):
        if not a.dry_run and os.path.exists(out_json):
            os.remove(out_json)          # an older selection must not be used by the table plans
            msg += f" ({os.path.relpath(out_json, ROOT)} removed)"
        print(msg)
        sys.exit(status)

    rows = load(a.exp)
    if not rows:
        fail(f"no results in results/raw/{a.exp}", 1)
    cov = coverage(a.exp, rows)
    incomplete = {m: c for m, c in cov.items() if c["missing"]}
    for m, c in cov.items():
        if c["unplanned"]:
            print(f"NOTE: {m}: ignoring {len(c['unplanned'])} tag(s) not in the current grid: {c['unplanned'][:5]}...")
        if c["extra_runs"]:
            print(f"NOTE: {m}: ignoring {len(c['extra_runs'])} run(s) outside the dev settings x seeds: {c['extra_runs'][:3]}")
        if c["stale_runs"]:
            print(f"STALE: {m}: {len(c['stale_runs'])} run(s) made with a different configuration than planned (excluded, "
                  f"counted as missing), e.g. {c['stale_runs'][0]}")
    for m, c in incomplete.items():
        n_tags = len({t for t, _, _ in c["missing"]})
        print(f"MISSING: {m}: {len(c['missing'])} of {len(c['planned']) * N_SETTINGS * N_SEEDS} planned runs "
              f"({n_tags} configurations), e.g. {c['missing'][:3]}")
    if incomplete and not (a.dry_run or a.allow_partial):
        fail("planned runs are missing: finish the search (launch.py skips finished runs and handles stale ones), "
             "or pass --dry-run / --allow-partial", 1)
    rows = {k: v for k, v in rows.items() if k[1] in cov.get(k[0], {}).get("planned", {})}   # drop unplanned tags
    rows = {k: {s: rs for s, rs in per.items() if rs} for k, per in rows.items()}
    rows = {k: per for k, per in rows.items() if per}
    devices = defaultdict(set)
    for (m, _), per in rows.items():
        for rs in per.values():
            devices[m] |= {device_class(r) for r in rs} - {None}
    mixed = {m: sorted(d) for m, d in devices.items() if len(d) > 1}
    by_model = defaultdict(list)
    for s in summarize(rows):
        by_model[s["model"]].append(s)
    title = "PINN4SOH per-battery scaling" if a.exp == "hp" else "leakage-free (train-battery statistics) scaling"
    if a.exp == "hp":
        grid_text = ("Grid: base grid (7 learning rates x 3 x 3 knob values; x 2 dropout variants for Ours and PINN) plus the "
                     "one-step edge extensions of plans.EXTRA (values marked *), repeated until every optimum is interior, "
                     "at a natural bound or feasible-range end (plans.NATURAL_BOUNDS, KNOB_RANGE), at a declared "
                     "loss-weight limit (plans.WEIGHT_LIMITS) or accepted (plans.ACCEPTED_EDGES).")
        extend_text = "extend plans.EXTRA[model][knob] and re-run the search (launch.py --plan hp_ours hp_baselines)"
    else:
        grid_text = ("Grid: the learning-rate axis only (plans.model_lrs + EXTRA_LF_LRS, values marked *); every other "
                     "override is fixed at the main selection (results/selected_configs.json).")
        extend_text = ("extend plans.EXTRA_LF_LRS[model] (not plans.EXTRA, which changes the main grid) and re-run "
                       "launch.py --plan hp_lf")
    lines = [f"# Hyper-parameter selection on the battery-level dev split ({title})", "",
             "Dev split: training batteries #3/#7 (#13 for 3C) held out as dev-test batteries; the test batteries "
             "(#4/#8/#14) are never used.",
             f"Score = mean over the {N_SETTINGS} dev settings (6 single-protocol + all-protocol) of the "
             f"{N_SEEDS}-seed mean dev MAPE (%). Configurations with a failed, diverged (non-finite loss at some epoch) "
             "or non-finite run, or with missing runs, are ranked after every complete one.", grid_text,
             "", "## Budget and selection", "",
             "| model | configurations (complete / planned) | runs | selected | dev MAPE % | dev RMSE % | grid edges |",
             "|---|---|---|---|---|---|---|"]
    selected, details, edge_msgs, invalid = {}, [], [], []
    rank = lambda s: (not s["valid"], _fin(s["mape"]), _fin(s["rmse"]))  # noqa: E731
    for model in sorted(by_model):
        cand = sorted(by_model[model], key=rank)
        best = cand[0]
        tag_ov = cov[model]["planned"]
        if best["tag"] not in tag_ov:
            fail(f"{model}: selected tag {best['tag']} is not in the current {a.exp} grid", 1)
        ov = tag_ov[best["tag"]]
        tuned = ("lr",) + (tuple(plans.knob_values(model)) if a.exp == "hp" else ())
        tried = defaultdict(set)
        for t, o in tag_ov.items():
            for k in tuned:
                if k in o:
                    tried[k].add(o[k])
        flags = edge_flags(model, ov, tried) if best["valid"] else []
        texts = [_flag_text(*f) for f in flags]
        open_edges = [t for f, t in zip(flags, texts) if f[2] == "edge"]
        if not best["valid"]:
            texts.append("no valid configuration")
            invalid.append(model)
        edge_msgs += [f"{model}: {t}" for t in open_edges]
        selected[model] = dict(tag=best["tag"], overrides=ov,
                               config={k: v for k, v in make_config(model, ov).items() if k != "threads"},
                               dev_mape=best["mape"], dev_rmse=best["rmse"], n_configs=len(cand),
                               n_configs_planned=len(tag_ov), n_runs=sum(c["n_runs"] for c in cand), edge_warnings=texts,
                               open_edges=open_edges, devices=sorted(devices.get(model, [])),
                               grid_sha=plans.grid_sha(a.exp, model),
                               complete_grid=not cov[model]["missing"], n_missing_runs=len(cov[model]["missing"]))
        n_complete = sum(c["complete"] for c in cand)
        lines.append(f"| {model} | {n_complete} / {len(tag_ov)} | {sum(c['n_runs'] for c in cand)} | `{best['tag']}` | "
                     f"{best['mape']:.3f} | {best['rmse']:.3f} | {'; '.join(texts) if texts else '-'} |")
        details += [f"## {model}", "", *[f"- {x}" for x in _axes_lines(model, a.exp)], "",
                    "| rank | config | dev MAPE % | dev RMSE % | runs | failed or diverged | median best epoch | "
                    + " | ".join(s.split(':', 1)[1] for s in plans.DEV_SETTINGS) + " |",
                    "|---|---|---|---|---|---|---|" + "---|" * N_SETTINGS]
        for i, c in enumerate(cand):
            per = " | ".join(f"{c['per_setting'].get(s, float('nan')):.3f}" for s in plans.DEV_SETTINGS)
            details.append(f"| {i + 1} | `{c['tag']}` | {c['mape']:.3f} | {c['rmse']:.3f} | {c['n_runs']} | {c['n_bad']} | "
                           f"{c['best_epoch_median']:.0f} | {per} |")
        details.append("")
    if a.exp == "hp":
        lines += ["", "Extension rounds (plans.EXTRA): " + "; ".join(
            f"{m}: " + ", ".join(f"{k} {vs}" for k, vs in e.items()) for m, e in plans.EXTRA.items())]
        if plans.ACCEPTED_EDGES:
            lines += [f"Accepted edges (plans.ACCEPTED_EDGES): {plans.ACCEPTED_EDGES}"]
        lines += ["", "## Equal-budget check (informational; not used for the selection)", "",
                  "Best configuration of each model's base grid alone (the 7 base learning rates x the 3 x 3 base knob "
                  "values, default dropout variant: 63 configurations), ranked by the same rule, next to the selection "
                  "from the full grid.", "",
                  "| model | base-grid best | valid | dev MAPE % | full-grid selection | dev MAPE % | gain from the extra "
                  "budget (pp) |", "|---|---|---|---|---|---|---|"]
        for model in sorted(by_model):
            base = plans.base_grid_tags(model)
            cb = sorted([c for c in by_model[model] if c["tag"] in base], key=rank)
            if not cb or model not in selected:
                continue
            b, f = cb[0], selected[model]
            lines.append(f"| {model} | `{b['tag']}` | {'yes' if b['valid'] else 'no'} | {b['mape']:.3f} | `{f['tag']}` | "
                         f"{f['dev_mape']:.3f} | {b['mape'] - f['dev_mape']:.3f} |")
    lines += ["", *details]
    for m, s in selected.items():
        print(f"{m:12s} {s['tag']:40s} dev MAPE {s['dev_mape']:.3f}%  RMSE {s['dev_rmse']:.3f}%  ({s['n_configs']} configs)")
        for t in s["edge_warnings"]:
            print(f"   {'WARNING' if t.startswith('EDGE') or t.startswith('no valid') else 'note'}: {t}")
    problems = []        # (exit status, banner): every problem is reported, the exit status is the highest one
    if edge_msgs:
        problems.append((3, f"**GRID EDGES -- no selection written**: {extend_text}: " + "; ".join(edge_msgs)))
    if invalid:
        problems.append((4, f"**NO VALID CONFIGURATION -- no selection written**: {invalid} (every configuration has "
                            "a failed or diverged run)"))
    if mixed:
        problems.append((5, f"**MIXED DEVICES -- no selection written**: {mixed}"))
    if a.dry_run:
        for _, msg in problems:
            print(msg)
        print("(dry run: nothing written)")
        return
    banners = [msg for _, msg in problems]
    if incomplete:
        banners.append(f"**PARTIAL GRID** (--allow-partial): missing runs for {sorted(incomplete)}")
    for msg in reversed(banners):
        lines[1:1] = ["", msg]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    open(os.path.join(ROOT, "results", f"hp_selection{suffix}.md"), "w").write("\n".join(lines) + "\n")
    if problems:
        fail("\n".join(msg for _, msg in problems), max(st for st, _ in problems))
    with open(out_json, "w") as f:
        json.dump(selected, f, indent=1)


if __name__ == "__main__":
    main()
