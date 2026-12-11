#!/usr/bin/env python
"""Summary of the external validation on TJU (ext_study/PROTOCOL.md): trees (ext_gbr.py) and networks (ext_nets.py).

Per protocol and group: fixed-split MAPE / RMSE (networks: mean over seeds), battery-level CV MAPE (mean over the
folds) with the paired per-cell difference to PI-MTL (per-cell MAPE, networks averaged over seeds; mean over the cells
+- bootstrap SE stratified by (batch, condition), 2000 resamples, seed 0) and cells won, and transfer MAPE (mean
over the leave-one-condition-out settings) with the paired per-setting difference to PI-MTL (+- SD / sqrt(n)) and
settings won.  Pooled rows: TJU (the three batches together); the pooled CV MAPE is the mean over the 12 folds (each
batch weighted equally, 'mape') and the mean over the 130 cells of the per-cell MAPE ('cell_mape').  The same paired
differences are also computed against SRIC-GBR ('vs_sric', for the ablation of its inputs) and, in the transfer
settings, against PI-MTL at the XJTU learning rate ('vs_frozen').
Networks: the learning-rate factor selected on the batch's dev cells (results/nets_lr_selection.json); 'MODEL@f1' =
the factor frozen at 1 (the XJTU learning rate; ext_nets.py --phase frozen) in the transfer settings.
'MODEL+ens' = the network's seed ensemble (mean of the seeds' predictions, from pred.npz; the form in which the
networks are deployed); 'MODEL@ext' = the factor selected over the extended learning-rate grid
(results/nets_lr_extension.json; the protocol's factor where the extension does not apply); cycle-index controls
'GBR:kNN_t' and 'GBR:kNN_t_run' (ext_gbr.py).

  python ext_study/ext_summary.py [--tag T] -> ext_study/results/ext_summary{_T}.json and ext_summary{_T}.md
      (--tag T: the trees of gbr_ext_T.json; networks unchanged)
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext_data as D  # noqa: E402
from ext_nets import MODELS, RUNS, SEEDS, slug  # noqa: E402

PROTS = ["lf"]      # the leakage-free evaluation of the article (ext_data.py also implements "pp")
TREES = ["SRIC", "SRICstat", "SRICnoref", "F17", "SRICq", "SRICnot", "kNN_t", "kNN_t_run"]
NAMES = {"GBR:SRIC": "SRIC-GBR", "GBR:SRICstat": "SRIC-stat-GBR", "GBR:SRICnoref": "GBR (curve + 16 statistics)",
         "GBR:F17": "GBR (17 statistics)", "Ours": "PI-MTL", "PINN": "PINN4SOH",
         "GBR:SRICq": "GBR (window charge + 16 statistics)", "GBR:SRICnot": "GBR (SRIC without cycle index)",
         "Ours@f1": "PI-MTL, factor 1", "PINN@f1": "PINN4SOH, factor 1", "Transformer": "Transformer",
         "GBR:kNN_t": "25-NN (cycle index)", "GBR:kNN_t_run": "25-NN (cycle index, per condition)",
         "Ours+ens": "PI-MTL (seed ensemble)", "PINN+ens": "PINN4SOH (seed ensemble)",
         "Transformer+ens": "Transformer (seed ensemble)", "Ours@ext": "PI-MTL, extended grid",
         "Ours@ext+ens": "PI-MTL, extended grid (seed ensemble)", "Ours@f1+ens": "PI-MTL, factor 1 (seed ensemble)",
         "PINN@f1+ens": "PINN4SOH, factor 1 (seed ensemble)"}
EXTRA_NETS = {"lf": ["Transformer", "Ours+ens", "PINN+ens", "Transformer+ens", "Ours@ext", "Ours@ext+ens"]}
FROZEN = ["Ours@f1", "PINN@f1", "Ours@f1+ens", "PINN@f1+ens"]
_SEL: dict = {}
REF = "Ours"
SRIC = "GBR:SRIC"          # second reference of the paired differences (ablation)


TAG = ""                   # --tag T: the trees of gbr_ext_T.json


def load_gbr():
    p = os.path.join(HERE, "results", f"gbr_ext{'_' + TAG if TAG else ''}.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def net_files(model, prot, setting, name="result.json"):
    """files of the declared seeds (ext_nets.SEEDS) of the selected factor ('MODEL@f1': factor 1; 'MODEL@ext': extended
    grid); a missing planned run or a seed outside the plan stops the summary"""
    kind = setting.split(":")[0]
    kind = "transfer" if kind == "loco" else kind
    if not _SEL:
        from ext_nets import EXTENSION, SELECTION
        _SEL.update(json.load(open(SELECTION)))
        _SEL["ext"] = json.load(open(EXTENSION)) if os.path.exists(EXTENSION) else {}
    key = f"{model.split('@')[0]}|{prot}|{setting.split(':')[1]}"
    if model.endswith("@ext"):
        model, f = model[:-4], _SEL["ext"].get(key, _SEL[key])["factor"]
    elif "@f" in model:
        model, f = model.split("@f")[0], float(model.split("@f")[1])
    else:
        f = _SEL[key]["factor"]
    d = os.path.join(RUNS, model, prot, slug(setting), f"f{f:g}")
    found = sorted(int(os.path.basename(os.path.dirname(p))[4:]) for p in glob.glob(os.path.join(d, "seed*", name)))
    if found != SEEDS[kind]:
        raise RuntimeError(f"{model} {prot} {setting} f{f:g}: {name} of seeds {found}, expected {SEEDS[kind]}; "
                           "no summary written")
    return [os.path.join(d, f"seed{k}", name) for k in SEEDS[kind]]


def net_runs(model, prot, setting):
    """list of result dicts, one per declared seed; a failed run (no finite validation score, non-finite test error)
    stops the summary"""
    rs = [json.load(open(f)) for f in net_files(model, prot, setting)]
    bad = [r.get("seed") for r in rs if r.get("failed") or not np.isfinite(r["test"]["MAPE"])]
    if bad:
        raise RuntimeError(f"{model} {prot} {setting}: failed runs, seeds {bad}; no summary written")
    return rs


def ensemble(model, prot, setting):
    """seed ensemble: (y_true, mean prediction, battery, names) from the seeds' pred.npz, or None"""
    files = net_files(model, prot, setting, "pred.npz")
    if not files:
        return None
    zs = [np.load(f, allow_pickle=True) for f in files]
    if not all(np.isfinite(z["y_pred"]).all() for z in zs):
        raise RuntimeError(f"{model} {prot} {setting}: non-finite predictions of a failed run; no summary written")
    for z in zs[1:]:
        assert np.array_equal(z["y_true"], zs[0]["y_true"]) and np.array_equal(z["battery"], zs[0]["battery"])
    return (zs[0]["y_true"].astype(np.float64), np.mean([z["y_pred"].astype(np.float64) for z in zs], 0),
            zs[0]["battery"], [str(n) for n in zs[0]["names"]])


def ens_metrics(model, prot, setting):
    e = ensemble(model, prot, setting)
    if e is None:
        return None
    y, p, b, names = e
    ape = np.abs(p - y) / np.abs(y)
    return dict(MAPE=100 * float(ape.mean()), RMSE=100 * float(np.sqrt(np.mean((p - y) ** 2))),
                cells={n: 100 * float(ape[b == i].mean()) for i, n in enumerate(names) if (b == i).any()})


class Src:
    """MAPE and RMSE in % (the trees' file stores %, the networks' result.json fractions)"""

    def __init__(self, prot):
        self.prot, self.g = prot, load_gbr().get(prot, {})

    def mape(self, m, setting):
        if m.endswith("+ens"):
            e = ens_metrics(m[:-4], self.prot, setting)
            return None if e is None else e["MAPE"]
        if m.startswith("GBR:"):
            v = self.g.get(setting, {}).get(m[4:])
            return None if v is None else v["MAPE"]
        rs = net_runs(m, self.prot, setting)
        return 100 * float(np.mean([r["test"]["MAPE"] for r in rs])) if rs else None

    def rmse(self, m, setting):
        if m.endswith("+ens"):
            e = ens_metrics(m[:-4], self.prot, setting)
            return None if e is None else e["RMSE"]
        if m.startswith("GBR:"):
            v = self.g.get(setting, {}).get(m[4:])
            return None if v is None else v["RMSE"]
        rs = net_runs(m, self.prot, setting)
        return 100 * float(np.mean([r["test"]["RMSE"] for r in rs])) if rs else None

    def per_cell(self, m, setting):
        """{cell: MAPE %} of one setting (networks: mean over seeds; '+ens': of the seed ensemble)"""
        if m.endswith("+ens"):
            e = ens_metrics(m[:-4], self.prot, setting)
            return None if e is None else e["cells"]
        if m.startswith("GBR:"):
            v = self.g.get(setting, {}).get(m[4:])
            return None if v is None else {n: 100 * s / k for n, (s, k) in v["per_battery"].items()}
        rs = net_runs(m, self.prot, setting)
        if not rs:
            return None
        cells = rs[0]["per_battery"].keys()
        return {n: 100 * float(np.mean([r["per_battery"][n]["MAPE"] for r in rs])) for n in cells}


def boot_se(diff: dict, n_boot=2000, seed=0):
    names = sorted(diff)
    conds = {}
    for n in names:
        conds.setdefault((D.BATS[n]["group"], D.BATS[n]["cond"]), []).append(diff[n])
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        vals = np.concatenate([rng.choice(v, len(v)) for v in conds.values()])
        means.append(vals.mean())
    return float(np.std(means))


def cv_block(src, models, groups):
    out = {}
    for m in models:
        folds = [s for g in groups for s in D.settings("cv") if s.split(":")[1] == g]
        vals = [src.mape(m, s) for s in folds]
        cells = {}
        for s in folds:
            pc = src.per_cell(m, s)
            if pc is None:
                cells = None
                break
            cells.update(pc)
        out[m] = dict(mape=float(np.mean(vals)) if all(v is not None for v in vals) else None, cells=cells,
                      cell_mape=None if cells is None else float(np.mean(list(cells.values()))))
    for key, r in (("vs_ref", REF), ("vs_sric", SRIC)):
        ref = out.get(r, {}).get("cells")
        for m, v in out.items():
            if m == r or v["cells"] is None or ref is None:
                continue
            d = {n: v["cells"][n] - ref[n] for n in ref}
            v[key] = dict(mean=float(np.mean(list(d.values()))), se=boot_se(d),
                          won=int(sum(x < 0 for x in d.values())), n=len(d))
    return out


def cv_test_cells(cv):
    """battery-level CV restricted to the fixed-split test cells (26 of the 130), which took no part in the networks'
    learning-rate selection (dev runs: trained without the test and dev cells, scored on the dev cells): per-cell MAPE
    mean and paired difference to PI-MTL, as in cv_block"""
    test = sorted(n for n, b in D.BATS.items() if b["group"].startswith("TJU") and b["is_test"])
    out = {}
    ref = cv.get(REF, {}).get("cells")
    for m, v in cv.items():
        if v["cells"] is None:
            continue
        o = dict(n=len(test), cell_mape=float(np.mean([v["cells"][n] for n in test])))
        if m != REF and ref is not None:
            d = {n: v["cells"][n] - ref[n] for n in test}
            o["vs_ref"] = dict(mean=float(np.mean(list(d.values()))), se=boot_se(d),
                               won=int(sum(x < 0 for x in d.values())), n=len(d))
        out[m] = o
    return out


def transfer_block(src, models, groups):
    out = {}
    sets = [s for g in groups for s in D.settings("transfer") if s.split(":")[1] == g]
    for m in models:
        vals = {s: src.mape(m, s) for s in sets}
        out[m] = dict(mape=float(np.mean(list(vals.values()))) if all(v is not None for v in vals.values()) else None,
                      per_setting=vals)
    for key, r in (("vs_ref", REF), ("vs_sric", SRIC), ("vs_frozen", f"{REF}@f1")):
        ref = out.get(r, {}).get("per_setting")
        for m, v in out.items():
            if m == r or v["mape"] is None or ref is None or any(x is None for x in ref.values()):
                continue
            d = np.array([v["per_setting"][s] - ref[s] for s in sets])
            v[key] = dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
                          won=int((d < 0).sum()), n=len(d))
    return out


def main():
    global TAG
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    TAG = ap.parse_args().tag
    sfx = f"_{TAG}" if TAG else ""
    models = [f"GBR:{t}" for t in TREES] + MODELS
    res = {}
    lines = ["# External validation (TJU) — summary", "", "MAPE in %. CV MAPE: mean over the folds (4 per batch; pooled: "
             "the 12 folds, batches weighted equally) and mean over the cells of the per-cell MAPE (the article's CV "
             "values); CV Δ: paired per-cell difference to PI-MTL, mean over the cells (± stratified bootstrap SE), so "
             "it is the difference of the cell means; won = cells more accurate than PI-MTL. Transfer: mean over the "
             "leave-one-condition-out settings; Δ per setting (± SD/√n) against PI-MTL at its re-selected learning "
             "rate, won = settings; the article's Table 3 pairs the transfer against PI-MTL at its XJTU learning rate "
             "(factor 1, listed below each table).", ""]
    for prot in PROTS:
        src = Src(prot)
        res[prot] = {}
        tju = list(D.GROUPS)
        for label, groups in [(g, [g]) for g in tju] + [("TJU (pooled)", tju)]:
            ms = list(models) + EXTRA_NETS.get(prot, [])
            fixed = {m: dict(mape=src.mape(m, f"fixed:{groups[0]}"), rmse=src.rmse(m, f"fixed:{groups[0]}"))
                     for m in ms} if len(groups) == 1 else None
            cv = cv_block(src, ms, groups)
            tr = transfer_block(src, ms + (FROZEN if prot == "lf" else []), groups)
            res[prot][label] = dict(fixed=fixed, cv={m: {k: v for k, v in d.items() if k != "cells"} for m, d in cv.items()},
                                    cv_cells={m: d["cells"] for m, d in cv.items()}, transfer=tr)
            if label == "TJU (pooled)":
                res[prot][label]["cv_fixed_test_cells"] = cv_test_cells(cv)
            lines += [f"## {prot} — {label}", "", "| Model | fixed MAPE | fixed RMSE | CV MAPE (fold mean) | CV MAPE (cell mean) | "
                      "CV Δ (cell mean) | won | transfer MAPE | Δ | won |", "|---|---|---|---|---|---|---|---|---|---|"]
            f2 = lambda x: "–" if x is None else f"{x:.2f}"  # noqa: E731
            for m in ms:
                fx = fixed[m] if fixed else {}
                c, t = cv[m], tr[m]
                cvs = c.get("vs_ref")
                ts = t.get("vs_ref")
                lines.append(f"| {NAMES[m]} | {f2(fx.get('mape'))} | {f2(fx.get('rmse'))} | {f2(c['mape'])} | {f2(c.get('cell_mape'))} | "
                             + (f"{cvs['mean']:+.2f} ± {cvs['se']:.2f} | {cvs['won']}/{cvs['n']}" if cvs else "– | –")
                             + f" | {f2(t['mape'])} | "
                             + (f"{ts['mean']:+.2f} ± {ts['se'] if ts['se'] is not None else float('nan'):.2f} | {ts['won']}/{ts['n']}" if ts else "– | –")
                             + " |")
            lines.append("")
            for m in ms:
                c, t = cv[m].get("vs_sric"), tr[m].get("vs_sric")
                if c or t:
                    lines.append(f"- {NAMES[m]} vs SRIC-GBR: CV "
                                 + (f"{c['mean']:+.2f} ± {c['se']:.2f} ({c['won']}/{c['n']} cells better)" if c else "–")
                                 + "; transfer "
                                 + (f"{t['mean']:+.2f} ± {t['se'] if t['se'] is not None else float('nan'):.2f} "
                                    f"({t['won']}/{t['n']} settings better)" if t else "–"))
            for m in (FROZEN if prot == "lf" else []):
                t = tr[m]
                ts = t.get("vs_ref")
                lines.append(f"- {NAMES[m]}: transfer {f2(t['mape'])}"
                             + (f" ({ts['mean']:+.2f} ± {ts['se']:.2f} vs PI-MTL as selected)" if ts else ""))
            for m in ms:
                t = tr[m].get("vs_frozen")
                if t:
                    lines.append(f"- {NAMES[m]} vs PI-MTL, factor 1 (transfer): {t['mean']:+.2f} ± "
                                 f"{t['se'] if t['se'] is not None else float('nan'):.2f} "
                                 f"({t['won']}/{t['n']} settings better)")
            lines.append("")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results", f"ext_summary{sfx}.json"), "w"), indent=1)
    open(os.path.join(HERE, "results", f"ext_summary{sfx}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
