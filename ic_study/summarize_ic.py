#!/usr/bin/env python
"""Results of the IC study's deep models against the reproduction's models.

Fixed split (ictest / ictest_lf; 10 seeds): Table 3 (all-dataset) and Table 1 (mean over the six single-protocol
settings), next to the reproduction's runs of the same settings and seeds (runs/table{3,1}{,_lf}, plan-checked by
experiments/run.checked_runs).

Battery-level cross-validation (iccv / iccv_lf; all-dataset, 4 folds x 3 repetitions x 3 seeds): every model, the
reproduction's dev-selected models included, on the same folds and seeds.  Per fold: mean test MAPE over the seeds
("single") and the MAPE of the seed-averaged prediction ("ensemble").  Paired comparison with Ours at battery level:
per battery, the difference of its MAPE averaged over the 3 repetitions (every battery is tested once per
repetition), mean over the 55 batteries with a protocol-stratified battery-bootstrap standard error (2,000
resamples) and the number of batteries won (the 12 folds reuse the batteries and overlap in training data, so a
fold-level standard error would be optimistic).  Per-protocol MAPE: per-battery MAPE averaged over the protocol's
batteries and repetitions.

Test cells' reference: the models with reference-differenced inputs are scored on the
predictions with the causal reference of the test cells (pred_causal.npz / pred_causal_clip.npz of
ic_study/causal_infer.py; registry.REF_RULE); the study's other custom-input models, which have no such predictions,
are left out.  --archived reproduces the archived summaries (pred.npz of every model).

Rows: 'all' = every test row; 'clean' = only the rows whose charge reaches 3.80 V at least 120 s after the start of CC
charging (ic_study/transient.py: on the other rows the lowest bins of the 3.80-4.20 V IC window measure the
post-step transient), the same rows for every model.

Conventions: failed runs are excluded and counted (n ok / failed / missing), seed
standard deviations use ddof = 0.  Uncertainty: Spearman(score, |error|) / relative risk at 80% coverage (mean
|error| of the 80% lowest-score samples / mean |error| of all; 1 = uninformative) of the seed spread and, for the
models with a DAGMM, of the energy, each against the same error targets: the seed-averaged prediction ('ens.': spread,
mean energy over seeds) and each run's own prediction ('single': spread, that run's energy; mean over seeds).

Cross-protocol pairs (icpair / icpair_lf; train on the training batteries of two protocols, test on the test batteries
of the four others; 15 pairs x 3 seeds): mean over the pairs of the per-pair MAPE, next to the reproduction's Table 2
runs (paper protocol, 10 seeds) or, for icpair_lf, the reproduction's models re-run on the same pairs and seeds.  Paired
comparison with Ours: mean over the pairs of the MAPE difference, pairs won, and a leave-one-protocol-out jackknife
standard error (protocol j left out = the pairs that train on j dropped and j's batteries removed from the others'
test sets, the MAPE recomputed from the remaining rows; 6 replicates).

  python ic_study/summarize_ic.py [--exps ictest ictest_lf iccv iccv_lf icpair icpair_lf]
      -> ic_study/results/summary_<exp>.json, ic_study/results/summary_ic.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, HERE)
from mtlsoh.data import BATCHES, list_batteries  # noqa: E402
from run_ic import CV_SETTINGS, PAIR_SETTINGS, REFERENCE, TEST_SETTINGS, paths, plan  # noqa: E402
import transient  # noqa: E402

SINGLE = [s for s in TEST_SETTINGS if s.startswith("single:")]
ROWS = ("all", "clean")
N_BOOT = 2000


def rel_risk(score, err, cover=0.8):
    order = np.argsort(score, kind="stable")
    return float(err[order[:int(round(cover * len(err)))]].mean() / err.mean())


def mape(y, p):
    return 100 * float(np.mean(np.abs(p - y) / np.abs(y)))


def rmse(y, p):
    return 100 * float(np.sqrt(np.mean((p - y) ** 2)))


def load_runs(exp):
    """{(model, setting, seed): {'r': record, 'pred': path}} of the study's runs, checked against run_ic.plan"""
    import registry
    from run import config_diff
    registry.register()
    files = sorted(glob.glob(os.path.join(HERE, "raw", exp, "*", "*", "seed*.json")))
    present = sorted({os.path.basename(os.path.dirname(os.path.dirname(f))).split("@")[0] for f in files})
    planned = {(j["model"], j["tag"], j["setting"], j["seed"]): j["overrides"] for j in plan(exp, present)}
    out, bad = {}, []
    for f in files:
        r = json.load(open(f))
        k = (r["model"], r["tag"], r["setting"], r["seed"])
        if k not in planned:
            bad.append((f, "not in the plan"))
            continue
        d = config_diff(r["config"], r["model"], planned[k])
        if d:
            bad.append((f, d))
            continue
        if CAUSAL and registry.custom_inputs(r["model"]) and r["model"] not in CAUSAL_MODELS:
            continue
        job = dict(exp=exp, model=r["model"], tag=r["tag"], setting=r["setting"], seed=r["seed"])
        out[(r["model"], r["setting"], r["seed"])] = dict(r=r, pred=os.path.join(paths(job)[1], "pred.npz"))
    if bad:
        raise RuntimeError(f"{exp}: {len(bad)} runs do not match the plan, e.g. {bad[:3]}")
    return out


def load_reference(table):
    """the reproduction's table runs of the REFERENCE models: {(model, setting, seed): {'r', 'pred'}}"""
    from run import checked_runs, run_dir
    out = {}
    for f, r in checked_runs(table).items():
        if r.get("tag") or r["model"] not in REFERENCE:
            continue
        out[(r["model"], r["setting"], r["seed"])] = dict(
            r=r, pred=os.path.join(run_dir(table, r["model"], r["setting"], r["seed"]), "pred.npz"))
    return out


_CLEAN: dict = {}


def clean_mask(d):
    key = (tuple(str(n) for n in d["names"]), d["battery"].tobytes(), d["cycle"].tobytes())
    if key not in _CLEAN:
        m = np.zeros(len(d["y_true"]), bool)
        for bi, name in enumerate(d["names"]):
            s = d["battery"] == bi
            lt = transient.lead(str(name), 3.80)[d["cycle"][s].astype(int)]
            m[s] = np.isfinite(lt) & (lt >= transient.TMIN[4])
        _CLEAN[key] = m
    return _CLEAN[key]


PRED_FILE = "pred.npz"      # --clip: "pred_clip.npz" (inputs clipped to the training range, clip_infer.py)
CAUSAL = True               # --archived: False
CAUSAL_MODELS = ("ICPINN-dh", "ICPINN-d", "ICReg-dh", "ICReg-d", "Ours-d", "PINN-d")


def _pf(x):
    model = x["r"]["model"]
    if CAUSAL and model in CAUSAL_MODELS:
        f = x["pred"].replace("pred.npz", "pred_causal_clip.npz" if PRED_FILE == "pred_clip.npz" else "pred_causal.npz")
        assert os.path.exists(f) or not os.path.exists(x["pred"].replace("pred.npz", "model.pt")), f
        return f
    return x["pred"] if PRED_FILE == "pred.npz" else x["pred"].replace("pred.npz", PRED_FILE)


def group(runs, model, setting, seeds, transform=None):
    """{'all': metrics, 'clean': metrics, counts} of one (model, setting) over the seeds that ran and did not fail;
    None if no run is usable.  transform(P [seeds, rows], first pred.npz, setting) -> P' replaces the predictions
    (used for the blend of a network with the gradient-boosted trees, --hybrid)"""
    recs = [runs.get((model, setting, s)) for s in seeds]
    ok = [x for x in recs if x is not None and not x["r"].get("failed") and os.path.exists(_pf(x))]
    n_missing = sum(x is None for x in recs)
    if not ok:
        return None
    D = [np.load(_pf(x)) for x in ok]
    y = D[0]["y_true"].astype(np.float64)
    for d in D:
        assert np.array_equal(d["y_true"].astype(np.float64), y), (model, setting)
    P = np.stack([d["y_pred"].astype(np.float64) for d in D])
    if transform is not None:
        P = transform(P, D[0], setting)
    E = [d["energy_test"].astype(np.float64) for d in D] if all("energy_test" in d.files for d in D) else None
    bat, names = D[0]["battery"], [str(n) for n in D[0]["names"]]
    out = dict(n=len(ok), n_failed=len(recs) - n_missing - len(ok), n_missing=n_missing,
               n_params=ok[0]["r"]["n_params"], tag=ok[0]["r"].get("tag"))
    for rows in ROWS:
        msk = np.ones(len(y), bool) if rows == "all" else clean_mask(D[0])
        yy, PP = y[msk], P[:, msk]
        ens, spread = PP.mean(0), PP.std(0)
        err, single_err = np.abs(ens - yy), [np.abs(p - yy) for p in PP]
        single = np.array([mape(yy, p) for p in PP])
        g = dict(n_rows=int(msk.sum()), single_MAPE=float(single.mean()), single_MAPE_sd=float(single.std()),
                 single_RMSE=float(np.mean([rmse(yy, p) for p in PP])), ens_MAPE=mape(yy, ens), ens_RMSE=rmse(yy, ens),
                 spread_ens=(float(spearmanr(spread, err).correlation), rel_risk(spread, err)),
                 spread_single=(float(np.mean([spearmanr(spread, e).correlation for e in single_err])),
                                float(np.mean([rel_risk(spread, e) for e in single_err]))))
        if E is not None:
            EE = [e[msk] for e in E]
            g.update(energy_ens=(float(spearmanr(np.mean(EE, 0), err).correlation), rel_risk(np.mean(EE, 0), err)),
                     energy_single=(float(np.mean([spearmanr(e, a).correlation for e, a in zip(EE, single_err)])),
                                    float(np.mean([rel_risk(e, a) for e, a in zip(EE, single_err)]))))
        bb = bat[msk]
        g["per_battery"] = {names[b]: dict(single=float(np.mean([mape(yy[bb == b], p[bb == b]) for p in PP])),
                                           ens=mape(yy[bb == b], ens[bb == b]), n=int((bb == b).sum()))
                            for b in np.unique(bb)}
        out[rows] = g
    return out


def run_counts(runs, model, settings, seeds):
    """ok / failed / missing runs of a model over settings x seeds, counted from the run records, so that a setting
    whose runs all failed (group() returns None) still counts its failures"""
    out = dict(ok=0, failed=0, missing=0)
    for st in settings:
        recs = [runs.get((model, st, s)) for s in seeds]
        ok = sum(x is not None and not x["r"].get("failed") and os.path.exists(_pf(x)) for x in recs)
        missing = sum(x is None for x in recs)
        out["ok"] += ok
        out["failed"] += len(recs) - missing - ok
        out["missing"] += missing
    return out


def mean_groups(gs, rows):
    """average of the scalar metrics of several settings (Table 1)"""
    keys = ["single_MAPE", "single_RMSE", "ens_MAPE", "ens_RMSE"]
    out = {k: float(np.mean([g[rows][k] for g in gs])) for k in keys}
    for k in ("spread_ens", "spread_single", "energy_ens", "energy_single"):
        if k in gs[0][rows]:
            out[k] = tuple(float(np.mean([g[rows][k][i] for g in gs])) for i in range(2))
    return out


def fixed_split(exp, only=None, transform=None):
    lf = exp.endswith("_lf")
    sources = [("study", load_runs(exp))] + ([] if only else [
        ("reproduction", {**load_reference("table3" + ("_lf" if lf else "")),
                          **load_reference("table1" + ("_lf" if lf else ""))})])
    res = {}
    for src, runs in sources:
        for model in sorted({k[0] for k in runs if only is None or k[0] in only}):
            t3 = group(runs, model, "all", list(range(10)), transform)
            t1 = [group(runs, model, s, list(range(10)), transform) for s in SINGLE]
            counts = run_counts(runs, model, ["all"] + SINGLE, list(range(10)))   # also of the groups withheld below
            t1 = [g if g is not None and g["n"] == 10 else None for g in t1]
            if t3 is not None and t3["n"] != 10:   # a partial reproduction is not a result (as in cv())
                t3 = None
            row = dict(source=src, table3=t3, table1_complete=all(g is not None for g in t1), counts=counts)
            if row["table1_complete"]:
                row["table1"] = {rows: mean_groups(t1, rows) for rows in ROWS}
            row["table1_per_setting"] = {s: (None if g is None else {r: {k: v for k, v in g[r].items()
                                                                           if k != "per_battery"} for r in ROWS})
                                         for s, g in zip(SINGLE, t1)}
            if t3:
                for r in ROWS:
                    t3[r].pop("per_battery", None)
            res[model] = row
    return res


def _boot_se(d, groups, rng):
    idx_by = list(groups.values())
    boots = [d[np.concatenate([rng.choice(g, len(g)) for g in idx_by])].mean() for _ in range(N_BOOT)]
    return float(np.std(boots, ddof=1))


def cv(exp, only=None, transform=None):
    runs = load_runs(exp)
    proto = {b["name"]: b["batch"] for b in list_batteries()}
    models = sorted({k[0] for k in runs if only is None or k[0] in only})
    seeds = [0, 1, 2]
    folds = {model: {st: group(runs, model, st, seeds, transform) for st in CV_SETTINGS} for model in models}
    complete = {m: all(v is not None and v["n"] == len(seeds) for v in folds[m].values()) for m in models}
    res = {}
    for model in models:
        fs = folds[model]
        row = dict(complete=complete[model], n_folds=sum(v is not None for v in fs.values()),
                   counts=run_counts(runs, model, CV_SETTINGS, seeds))
        if not complete[model]:
            res[model] = row
            continue
        first = fs[CV_SETTINGS[0]]
        row.update(n_params=first["n_params"], tag=first["tag"])
        for rows in ROWS:
            r = {}
            for k in ("single_MAPE", "single_RMSE", "ens_MAPE", "ens_RMSE"):
                r[k] = float(np.mean([fs[s][rows][k] for s in CV_SETTINGS]))
            for k in ("spread_ens", "spread_single", "energy_ens", "energy_single"):
                if k in first[rows]:
                    r[k] = tuple(float(np.mean([fs[s][rows][k][i] for s in CV_SETTINGS])) for i in range(2))
            per = defaultdict(lambda: defaultdict(list))
            for s in CV_SETTINGS:
                for name, v in fs[s][rows]["per_battery"].items():
                    for k in ("single", "ens"):
                        per[name][k].append(v[k])
            pb = {n: {k: float(np.mean(v[k])) for k in v} for n, v in per.items()}
            r["per_protocol"] = {b: float(np.mean([v["single"] for n, v in pb.items() if proto[n] == b]))
                                 for b in BATCHES}
            r["_per_battery"] = pb
            row[rows] = r
        res[model] = row
    # paired battery-level comparison with Ours
    if res.get("Ours", {}).get("complete"):
        rng = np.random.default_rng(0)
        for model, row in res.items():
            if not row["complete"] or model == "Ours":
                continue
            for rows in ROWS:
                a, b = row[rows]["_per_battery"], res["Ours"][rows]["_per_battery"]
                names = sorted(set(a) & set(b))
                groups = defaultdict(list)
                for i, n in enumerate(names):
                    groups[proto[n]].append(i)
                for k in ("single", "ens"):
                    d = np.array([a[n][k] - b[n][k] for n in names])
                    row[rows][f"vs_Ours_{k}"] = dict(mean=float(d.mean()), se=_boot_se(d, groups, rng),
                                                     wins=int((d < 0).sum()), n=len(d))
    for row in res.values():          # kept for paired comparisons with other models (paper/make_tables.py)
        for rows in ROWS:
            if rows in row:
                row[rows]["per_battery"] = row[rows].pop("_per_battery")
    return res


def _pair_mape(per_battery, keep_battery, key="single"):
    """row-weighted MAPE over the kept test batteries of one pair, from the per-battery MAPEs and row counts"""
    items = [(v[key], v["n"]) for n, v in per_battery.items() if keep_battery(n)]
    return float(sum(m * k for m, k in items) / sum(k for _, k in items))


def pairs(exp, only=None, transform=None):
    runs = load_runs(exp)
    proto = {b["name"]: b["batch"] for b in list_batteries()}
    sources = [("study", runs, list(range(3)))]
    if exp == "icpair" and not only:
        sources.append(("reproduction", load_reference("table2"), list(range(10))))
    res = {}
    for src, rr, seeds in sources:
        for model in sorted({k[0] for k in rr if only is None or k[0] in only}):
            if model in res:        # the study's own run of a reference model takes precedence
                continue
            gs = {s: group(rr, model, s, seeds, transform) for s in PAIR_SETTINGS}
            ok = {s: g for s, g in gs.items() if g is not None}
            row = dict(source=src, complete=len(ok) == len(PAIR_SETTINGS) and all(g["n"] == len(seeds) for g in ok.values()),
                       n_pairs=len(ok), counts=run_counts(rr, model, PAIR_SETTINGS, seeds))
            if row["complete"]:
                row.update(n_params=next(iter(ok.values()))["n_params"], tag=next(iter(ok.values()))["tag"])
                for rows in ROWS:
                    r = {k: float(np.mean([g[rows][k] for g in ok.values()]))
                         for k in ("single_MAPE", "single_RMSE", "ens_MAPE", "ens_RMSE")}
                    for k in ("spread_ens", "spread_single", "energy_ens", "energy_single"):   # mean over the pairs
                        if all(k in g[rows] for g in ok.values()):
                            r[k] = tuple(float(np.mean([g[rows][k][i] for g in ok.values()])) for i in range(2))
                    r["per_pair"] = {s: g[rows]["single_MAPE"] for s, g in ok.items()}
                    r["_pb"] = {s: g[rows]["per_battery"] for s, g in ok.items()}
                    row[rows] = r
            res[model] = row
    if res.get("Ours", {}).get("complete"):
        for model, row in res.items():
            if not row["complete"] or model == "Ours":
                continue
            for rows in ROWS:
                a, b = row[rows], res["Ours"][rows]
                for k in ("single", "ens"):
                    d = np.array([_pair_mape(a["_pb"][s], lambda n: True, k) - _pair_mape(b["_pb"][s], lambda n: True, k)
                                  for s in PAIR_SETTINGS])
                    jk = []
                    for j in BATCHES:
                        keep = [s for s in PAIR_SETTINGS if j not in s.split(":")[1].split("+")]
                        jk.append(np.mean([_pair_mape(a["_pb"][s], lambda n: proto[n] != j, k)
                                           - _pair_mape(b["_pb"][s], lambda n: proto[n] != j, k) for s in keep]))
                    jk = np.array(jk)
                    se = float(np.sqrt((len(jk) - 1) / len(jk) * np.sum((jk - jk.mean()) ** 2)))
                    row[rows][f"vs_Ours_{k}"] = dict(mean=float(d.mean()), se=se, wins=int((d < 0).sum()), n=len(d))
    for row in res.values():          # kept for paired comparisons with other models (paper/make_tables.py)
        for rows in ROWS:
            if rows in row:
                row[rows]["per_pair_battery"] = row[rows].pop("_pb")
    return res


def md_pair(exp, res):
    lines = [f"### Cross-protocol pairs ({exp}): train on two protocols, test on the four unseen ones; mean over the "
             "15 pairs, test MAPE / RMSE %", "",
             "vs Ours: mean over the pairs of the MAPE difference ± leave-one-protocol-out jackknife SE, pairs won. "
             "Seeds per pair = runs / 15: study models 3; reproduction rows 10 with the per-battery scaling (its "
             "Table 2 runs) and 3 in the leakage-free evaluation.", "",
             "| model | params | runs ok/failed/missing | MAPE | RMSE | vs Ours | seed-ens. MAPE | clean MAPE | clean vs Ours |",
             "|---|---|---|---|---|---|---|---|---|"]
    order = sorted(res, key=lambda k: res[k]["all"]["single_MAPE"] if res[k]["complete"] else 1e9)
    vs = lambda r, k: (f"{r[k]['mean']:+.3f} ± {r[k]['se']:.3f}, {r[k]['wins']}/{r[k]['n']}" if k in r else "")  # noqa: E731
    for model in order:
        r, c = res[model], res[model]["counts"]
        name = f"{model} *(reproduction)*" if r["source"] == "reproduction" or model in REFERENCE else model
        if not r["complete"]:
            lines.append(f"| {name} | incomplete ({r['n_pairs']}/15 pairs) | {c['ok']}/{c['failed']}/{c['missing']} |"
                         + " |" * 6)
            continue
        a, cl = r["all"], r["clean"]
        lines.append(f"| {name} | {r['n_params']} | {c['ok']}/{c['failed']}/{c['missing']} | {a['single_MAPE']:.3f} | "
                     f"{a['single_RMSE']:.3f} | {vs(a, 'vs_Ours_single')} | {a['ens_MAPE']:.3f} | "
                     f"{cl['single_MAPE']:.3f} | {vs(cl, 'vs_Ours_single')} |")
    return lines + [""]


def _f(x, fmt="{:.3f}"):
    return "" if x is None else fmt.format(x)


def _uq(g, k):
    return f"{g[k][0]:.2f} / {g[k][1]:.2f}" if g and k in g else ""


def md_fixed(exp, out):
    lines = [f"### Fixed split ({exp}): test MAPE % (10 seeds; 'clean' = rows with lead >= 120 s to 3.80 V)", "",
             "| model | params | runs ok/failed/missing | T3 single (sd) | T3 10-seed ens. | T1 single | T1 10-seed ens. | "
             "T3 clean single | T3 clean ens. | T1 clean single | T1 clean ens. |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = sorted(out, key=lambda m: (out[m]["source"] != "reproduction", m))
    for m in order:
        v = out[m]
        t3, t1 = v.get("table3"), v.get("table1")
        c = v["counts"]
        name = f"{m} *(reproduction)*" if v["source"] == "reproduction" else m
        lines.append(f"| {name} | {t3['n_params'] if t3 else ''} | {c['ok']}/{c['failed']}/{c['missing']} | "
                     f"{_f(t3['all']['single_MAPE']) if t3 else ''} ({_f(t3['all']['single_MAPE_sd']) if t3 else ''}) | "
                     f"{_f(t3['all']['ens_MAPE']) if t3 else ''} | {_f(t1['all']['single_MAPE']) if t1 else ''} | "
                     f"{_f(t1['all']['ens_MAPE']) if t1 else ''} | {_f(t3['clean']['single_MAPE']) if t3 else ''} | "
                     f"{_f(t3['clean']['ens_MAPE']) if t3 else ''} | {_f(t1['clean']['single_MAPE']) if t1 else ''} | "
                     f"{_f(t1['clean']['ens_MAPE']) if t1 else ''} |")
    lines += ["", f"Uncertainty ({exp}, Table 3, all rows): Spearman / relative risk at 80% coverage", "",
              "| model | spread vs ens. error | mean energy vs ens. error | spread vs single error | energy vs single error |",
              "|---|---|---|---|---|"]
    for m in order:
        t3 = out[m].get("table3")
        if t3:
            g = t3["all"]
            lines.append(f"| {m} | {_uq(g, 'spread_ens')} | {_uq(g, 'energy_ens')} | {_uq(g, 'spread_single')} | "
                         f"{_uq(g, 'energy_single')} |")
    return lines + [""]


def md_cv(exp, res):
    lines = [f"### Battery-level CV ({exp}): all-dataset, 12 folds x 3 seeds, test MAPE %", "",
             "vs Ours: per-battery paired difference (mean over 55 batteries of the 3-repetition average) ± "
             "protocol-stratified battery-bootstrap SE, batteries won. 'clean': rows with lead >= 120 s to 3.80 V.", "",
             "| model | params | runs ok/failed/missing | single | vs Ours | 3-seed ens. | ens. vs Ours ens. | clean single | "
             "clean vs Ours | " + " | ".join(BATCHES) + " |", "|---|---|---|---|---|---|---|---|---|" + "---|" * len(BATCHES)]
    order = sorted(res, key=lambda k: res[k]["all"]["single_MAPE"] if res[k]["complete"] else 1e9)
    vs = lambda r, k: (f"{r[k]['mean']:+.3f} ± {r[k]['se']:.3f}, {r[k]['wins']}/{r[k]['n']}" if k in r else "")  # noqa: E731
    for model in order:
        r = res[model]
        c = r["counts"]
        if not r["complete"]:
            lines.append(f"| {model} | incomplete ({r['n_folds']}/12 folds) | {c['ok']}/{c['failed']}/{c['missing']} |"
                         + " |" * (6 + len(BATCHES)))
            continue
        a, cl = r["all"], r["clean"]
        lines.append(f"| {model}{' *(reproduction)*' if model in REFERENCE else ''} | {r['n_params']} | "
                     f"{c['ok']}/{c['failed']}/{c['missing']} | {a['single_MAPE']:.3f} | {vs(a, 'vs_Ours_single')} | "
                     f"{a['ens_MAPE']:.3f} | {vs(a, 'vs_Ours_ens')} | {cl['single_MAPE']:.3f} | "
                     f"{vs(cl, 'vs_Ours_single')} | " + " | ".join(f"{a['per_protocol'][b]:.3f}" for b in BATCHES) + " |")
    if not res.get("Ours", {}).get("complete"):
        lines.append("\nOurs is incomplete in this experiment: no paired comparison.")
    lines += ["", f"Uncertainty ({exp}, all rows, mean over folds): Spearman / relative risk at 80% coverage", "",
              "| model | spread vs ens. error | mean energy vs ens. error | spread vs single error | energy vs single error |",
              "|---|---|---|---|---|"]
    for model in order:
        if res[model]["complete"]:
            g = res[model]["all"]
            lines.append(f"| {model} | {_uq(g, 'spread_ens')} | {_uq(g, 'energy_ens')} | {_uq(g, 'spread_single')} | "
                         f"{_uq(g, 'energy_single')} |")
    return lines + [""]


def gbr_blend(exp, inp, w=0.5):
    """transform for group(): w * network + (1 - w) * the gradient-boosted trees on input set `inp`
    (paper/gbr_baselines.py predictions, aligned by battery name and cycle)"""
    # --archived: the trees with the archived reference of the test cells (gbr_baselines.py --tag archived)
    raw = json.load(open(os.path.join(ROOT, "paper", "results", "raw",
                                      "gbr_baselines_pred.json" if CAUSAL else "gbr_baselines_archived_pred.json")))
    norm = "train-stats" if exp.endswith("_lf") else "min-max"

    def f(P, d0, setting):
        g = raw[norm][setting][inp]
        gm = {(g["names"][b], int(c)): p for b, c, p in zip(g["battery"], g["cycle"], g["pred"])}
        gv = np.array([gm[(str(d0["names"][b]), int(c))] for b, c in zip(d0["battery"], d0["cycle"])])
        return w * P + (1 - w) * gv[None, :]
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=["ictest", "ictest_lf", "iccv", "iccv_lf", "icpair", "icpair_lf"])
    ap.add_argument("--hybrid", help="MODEL:GBR_INPUT -> results/summary_<exp>_hybrid.json with the blend "
                                     "0.5 * MODEL + 0.5 * GBR(GBR_INPUT) as model 'HYB:MODEL+GBR_INPUT'")
    ap.add_argument("--clip", help="MODEL: its predictions with the inputs clipped to the training range "
                                   "(pred_clip.npz) as model 'MODEL-clip' -> results/summary_<exp>_clip.json; with "
                                   "--hybrid MODEL:INPUT the blend 'HYB:MODEL-clip+INPUT' -> summary_<exp>_hybridclip.json")
    ap.add_argument("--archived", action="store_true", help="the archived predictions (pred.npz) of every model and "
                                                            "the archived trees; written as summary_*_archived.json")
    a = ap.parse_args()
    global PRED_FILE, CAUSAL
    CAUSAL = not a.archived
    arc = "" if CAUSAL else "_archived"        # never overwrite the causal summaries with the archived ones
    if a.clip:
        PRED_FILE = "pred_clip.npz"
    if a.hybrid or a.clip:
        model, inp = a.hybrid.split(":") if a.hybrid else (a.clip, None)
        sfx = ("hybrid" if a.hybrid else "") + ("clip" if a.clip else "")
        name = model + ("-clip" if a.clip else "")
        for exp in a.exps:
            if not glob.glob(os.path.join(HERE, "raw", exp, f"{model}@*")):
                continue
            kind = exp.replace("_lf", "")
            out = {"ictest": fixed_split, "iccv": cv, "icpair": pairs}[kind](exp, [model],
                                                                           gbr_blend(exp, inp) if inp else None)
            out = {(f"HYB:{name}+{inp}" if inp else name): v for v in out.values()}
            json.dump(out, open(os.path.join(HERE, "results", f"summary_{exp}_{sfx}{arc}.json"), "w"), indent=1)
            print(exp, "written", list(out))
        return
    md = ["# IC study: test results", ""]
    for exp in a.exps:
        if not glob.glob(os.path.join(HERE, "raw", exp, "*")):
            continue
        kind = exp.replace("_lf", "")
        out = {"ictest": fixed_split, "iccv": cv, "icpair": pairs}[kind](exp)
        json.dump(out, open(os.path.join(HERE, "results", f"summary_{exp}{arc}.json"), "w"), indent=1)
        md += {"ictest": md_fixed, "iccv": md_cv, "icpair": md_pair}[kind](exp, out)
    open(os.path.join(HERE, "results", f"summary_ic{arc}.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
