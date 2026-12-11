#!/usr/bin/env python
"""LaTeX tables of the paper from the study's summaries (ic_study/summarize_ic.py) and the gradient-boosting references
(paper/gbr_baselines.py).

Sources, per protocol ('lf' = leakage-free scaling = the paper's main protocol; 'pp' = PINN4SOH / PI-MTL's per-battery
scaling):
  fixed split   ic_study/results/summary_ictest{_lf}.json   (study models and the reproduction's runs, 10 seeds)
  battery CV    ic_study/results/summary_iccv{_lf}.json     (12 folds x 3 seeds, every model)
  pairs         ic_study/results/summary_icpair{_lf}.json   (15 cross-protocol pairs; study 3 seeds, reproduction 10)
  GBR           paper/results/gbr_baselines.json            (one fit per setting)
Missing entries print as '--'.  Paired comparisons: CV = per-battery difference averaged over the 3 repetitions, mean
over the 55 cells, protocol-stratified battery bootstrap SE (2,000 resamples), cells won; pairs = mean over the 15
pairs, leave-one-protocol-out jackknife SE, pairs won.
The CV MAPE of a model is the mean over the 55 cells of its per-cell MAPE (every cell
weighted equally, so that a difference of two CV MAPEs equals the mean paired per-cell difference; the mean over
the 12 folds of the row-weighted fold MAPE is kept as Source.cv_foldmean); every model in the form in which
it was selected (form(): the reproduced networks as single runs, mean over the seeds; the SRIC networks as seed
ensembles; blends as the average of the seed ensemble and the trees), and every network's seed ensemble shown next to
it; Table 2 restricted to the baselines and the proposed estimator, with the run-aware cycle-index control
(gbr_baselines.py, 'kNN_t_run'); the inputs of the trees on both datasets (table_inputs, with
ext_study/results/ext_summary.json) and the learners on the SRIC input (table_learners) as separate tables; the
transfer by test protocol (table_transfer_protocols).

  python paper/make_tables.py [--proposed MODEL] -> paper/tables/*.tex, paper/results/paper_numbers.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from mtlsoh.data import BATCHES, list_batteries  # noqa: E402

RES = os.path.join(ROOT, "ic_study", "results")
OUT = os.path.join(HERE, "tables")


class _Protocols(dict):
    """battery -> protocol of the XJTU cells, read on first use (importing this module needs no data)"""
    _loaded = False

    def _load(self):
        if not self._loaded:
            dict.update(self, {b["name"]: b["batch"] for b in list_batteries()})
            self._loaded = True
        return self

    def __getitem__(self, k):
        return dict.__getitem__(self._load(), k)

    def get(self, k, default=None):
        return dict.get(self._load(), k, default)

    def __contains__(self, k):
        return dict.__contains__(self._load(), k)

    def __iter__(self):
        return dict.__iter__(self._load())

    def __len__(self):
        return dict.__len__(self._load())

    def keys(self):
        return dict.keys(self._load())

    def values(self):
        return dict.values(self._load())

    def items(self):
        return dict.items(self._load())


PROTO = _Protocols()
PAIRS = [f"pair:{a}+{b}" for i, a in enumerate(BATCHES) for b in BATCHES[i + 1:]]
SINGLE = [f"single:{b}" for b in BATCHES]
CVS = [f"cv:{r}:{f}" for r in range(3) for f in range(4)]
NORM = {"lf": "train-stats", "pp": "min-max"}
SUFFIX = {"lf": "_lf", "pp": ""}
PROTO_TEX = {"2C": "2C", "3C": "3C", "R2.5": "R2.5", "R3": "R3", "RW": "RW", "satellite": "Sat."}

# display names (LaTeX)
NAMES = {
    "MLP": "MLP", "CNN": "CNN", "LSTM": "LSTM", "Transformer": "Transformer", "PINN": "PINN4SOH",
    "Ours": "PI-MTL", "GBR:F17": "GBR (16 statistics + $t$)", "GBR:SRIC": "SRIC-GBR",
    "GBR:SRICcv": "SRIC-GBR (reduced)", "GBR:SRICnoref": "GBR (curve + 16 statistics)",
    "ICReg-d": "SRIC-Net", "ICReg-dh": "SRIC-Net (reduced)",
    "ICPINN-d": "SRIC-PINN", "ICPINN-dh": "SRIC-PINN (reduced)", "Ours-d": "PI-MTL + $\\Delta$statistics",
    "PINN-d": "PINN4SOH + $\\Delta$statistics",
    "GBR:SRICstat": "GBR (16 statistics + differences)", "GBR:SRICq": "GBR (window charge + 16 statistics)",
    "GBR:SRICnot": "GBR (SRIC without $t$)", "GBR:kNN_t": "25-NN on $t$ alone",
    "GBR:kNN_t_run": "25-NN on $t$, per protocol$^a$",
}
REPRO = ["MLP", "CNN", "LSTM", "Transformer", "PINN", "Ours"]


def name_of(m):
    if m.startswith("HYB:"):
        deep, inp = m[4:].split("+", 1)
        return f"{name_of(deep)} + GBR"
    if m.endswith("-clip"):
        return f"{NAMES.get(m[:-5], m[:-5])}, clipped inputs"
    return NAMES.get(m, m)


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def gbr():
    p = os.path.join(HERE, "results", "gbr_baselines.json")
    return json.load(open(p)) if os.path.exists(p) else {}


# ------------------------------------------------------------------------------------------- accessors
_GBR_RAW: dict = {}


def gbr_rows(prot, setting, inp, rows):
    """(absolute percentage errors, row battery names) of the trees' prediction in one setting; rows='clean' keeps the
    rows whose charge reaches 3.80 V at least 120 s after the start of CC charging (ic_study/summarize_ic.clean_mask)"""
    if prot not in _GBR_RAW:
        raw = json.load(open(os.path.join(HERE, "results", "raw", "gbr_baselines_pred.json")))
        _GBR_RAW.update({p: raw[NORM[p]] for p in NORM})
    g = _GBR_RAW[prot][setting][inp]
    if ("labels", prot) not in _GBR_RAW:             # SOH label of every (battery, cycle) row of the protocol
        from mtlsoh.data import build_split
        sp = build_split("all", normalization=NORM[prot])  # its training and test cells are all 55 cells
        _GBR_RAW[("labels", prot)] = {(ps.names[b], int(c)): float(y) for ps in (sp["train_all"], sp["test"])
                                      for b, c, y in zip(ps.battery, ps.cycle, ps.y1)}
    labels = _GBR_RAW[("labels", prot)]
    names = np.array([g["names"][b] for b in g["battery"]])
    pred, cyc = np.asarray(g["pred"], np.float64), np.asarray(g["cycle"]).astype(int)
    ytrue = np.array([labels[(n, c)] for n, c in zip(names, cyc)])
    ape = 100 * np.abs(pred - ytrue) / ytrue
    if rows == "clean":
        sys.path.insert(0, os.path.join(ROOT, "ic_study"))
        import transient
        keep = np.zeros(len(ape), bool)
        for n in np.unique(names):
            sel = names == n
            lt = transient.lead(str(n), 3.80)[cyc[sel]]
            keep[sel] = np.isfinite(lt) & (lt >= transient.TMIN[4])
        ape, names = ape[keep], names[keep]
    return ape, names


class Source:
    """all results of one protocol, with a uniform interface for deep models and the GBR references"""

    def __init__(self, prot):
        self.prot = prot
        sfx = SUFFIX[prot]
        self.fixed = load(f"summary_ictest{sfx}.json")
        self.cv = load(f"summary_iccv{sfx}.json")
        self.pair = load(f"summary_icpair{sfx}.json")
        # blends of a network with the trees ('HYB:MODEL+INPUT'; summarize_ic.py --hybrid) and networks with the
        # inputs clipped to the training range ('MODEL-clip', 'HYB:MODEL-clip+INPUT'; summarize_ic.py --clip)
        for part in ("hybrid", "clip", "hybridclip"):
            self.fixed.update(load(f"summary_ictest{sfx}_{part}.json"))
            self.cv.update(load(f"summary_iccv{sfx}_{part}.json"))
            self.pair.update(load(f"summary_icpair{sfx}_{part}.json"))
        self.gbr = gbr().get(NORM[prot], {})

    # fixed split ------------------------------------------------------------------------------
    def t3(self, m, key="single_MAPE", rows="all"):
        if m.startswith("GBR:") and rows != "all":
            return None if "RMSE" in key else float(gbr_rows(self.prot, "all", m[4:], rows)[0].mean())
        if m.startswith("GBR:"):
            g = self.gbr.get("all", {}).get(m[4:])
            return None if g is None else g["MAPE" if "MAPE" in key else "RMSE"]
        v = self.fixed.get(m, {}).get("table3")
        return None if not v else v[rows][key]

    def t1(self, m, key="single_MAPE", rows="all"):
        if m.startswith("GBR:") and rows != "all":
            return None if "RMSE" in key else float(np.mean([gbr_rows(self.prot, s, m[4:], rows)[0].mean()
                                                             for s in SINGLE]))
        if m.startswith("GBR:"):
            gs = [self.gbr.get(s, {}).get(m[4:]) for s in SINGLE]
            return None if any(g is None for g in gs) else float(np.mean([g["MAPE" if "MAPE" in key else "RMSE"]
                                                                          for g in gs]))
        v = self.fixed.get(m, {}).get("table1")
        return None if not v else v[rows][key]

    def t1_setting(self, m, b, key="single_MAPE"):
        if m.startswith("GBR:"):
            g = self.gbr.get(f"single:{b}", {}).get(m[4:])
            return None if g is None else g["MAPE"]
        v = self.fixed.get(m, {}).get("table1_per_setting", {}).get(f"single:{b}")
        return None if not v else v["all"][key]

    def n_params(self, m):
        for src in (self.fixed.get(m, {}).get("table3") or {}, self.cv.get(m, {}), self.pair.get(m, {})):
            if src.get("n_params"):
                return src["n_params"]
        return None

    # battery-level CV -------------------------------------------------------------------------
    def cv_pb(self, m, key="single", rows="all"):
        """{battery: MAPE averaged over the 3 repetitions}"""
        if m.startswith("GBR:") and rows != "all":
            per = defaultdict(list)
            for s in CVS:
                ape, names = gbr_rows(self.prot, s, m[4:], rows)
                for n in np.unique(names):
                    per[n].append(float(ape[names == n].mean()))
            return {n: float(np.mean(v)) for n, v in per.items()}
        if m.startswith("GBR:"):
            per = defaultdict(list)
            for s in CVS:
                g = self.gbr.get(s, {}).get(m[4:])
                if g is None:
                    return None
                for n, (sa, k) in g["per_battery"].items():
                    per[n].append(100 * sa / k)
            return {n: float(np.mean(v)) for n, v in per.items()}
        v = self.cv.get(m, {})
        if not v.get("complete"):
            return None
        return {n: d[key] for n, d in v[rows]["per_battery"].items()}

    def cv_mape(self, m, key="single", rows="all"):
        """mean over the 55 cells of the per-cell MAPE (each averaged over the 3 repetitions): every cell weighted
        equally, as in the paired per-cell differences"""
        pb = self.cv_pb(m, key, rows)
        return None if pb is None else float(np.mean(list(pb.values())))

    def cv_foldmean(self, m, key="single", rows="all"):
        """mean over the 12 folds of the fold MAPE (row-weighted within a fold), as in summarize_ic"""
        if m.startswith("GBR:") and rows != "all":
            return float(np.mean([gbr_rows(self.prot, s, m[4:], rows)[0].mean() for s in CVS]))
        if m.startswith("GBR:"):
            gs = [self.gbr.get(s, {}).get(m[4:]) for s in CVS]
            return None if any(g is None for g in gs) else float(np.mean([g["MAPE"] for g in gs]))
        v = self.cv.get(m, {})
        return v[rows][f"{key}_MAPE"] if v.get("complete") else None

    def cv_proto(self, m, b):
        pb = self.cv_pb(m, ens_key(m))   # a blend is scored as selected (ensemble blend)
        return None if pb is None else float(np.mean([x for n, x in pb.items() if PROTO[n] == b]))

    # cross-protocol pairs ---------------------------------------------------------------------
    def pair_pb(self, m, key="single", rows="all"):
        """{pair: {battery: (MAPE, n rows)}}"""
        if m.startswith("GBR:"):
            out = {}
            for s in PAIRS:
                g = self.gbr.get(s, {}).get(m[4:])
                if g is None:
                    return None
                out[s] = {n: (100 * sa / k, k) for n, (sa, k) in g["per_battery"].items()}
            return out
        v = self.pair.get(m, {})
        if not v.get("complete"):
            return None
        return {s: {n: (d[key], d["n"]) for n, d in pb.items()} for s, pb in v[rows]["per_pair_battery"].items()}

    def pair_mape(self, m, key="single_MAPE", rows="all"):
        if m.startswith("GBR:"):
            gs = [self.gbr.get(s, {}).get(m[4:]) for s in PAIRS]
            return None if any(g is None for g in gs) else float(np.mean([g["MAPE" if "MAPE" in key else "RMSE"]
                                                                          for g in gs]))
        v = self.pair.get(m, {})
        return v[rows][key] if v.get("complete") else None


# ------------------------------------------------------------------------------------------- statistics
def paired_cv(a, b, n_boot=2000, seed=0):
    """a, b: {battery: MAPE}; returns mean difference a - b, protocol-stratified bootstrap SE, wins of a, n"""
    if a is None or b is None:
        return None
    names = sorted(set(a) & set(b))
    d = np.array([a[n] - b[n] for n in names])
    groups = defaultdict(list)
    for i, n in enumerate(names):
        groups[PROTO[n]].append(i)
    rng = np.random.default_rng(seed)
    boots = [d[np.concatenate([rng.choice(g, len(g)) for g in groups.values()])].mean() for _ in range(n_boot)]
    return dict(mean=float(d.mean()), se=float(np.std(boots, ddof=1)), wins=int((d < 0).sum()), n=len(d),
                rel=float(d.mean() / np.mean([b[n] for n in names])))


def _pmape(pb, keep):
    items = [(m, k) for n, (m, k) in pb.items() if keep(n)]
    return sum(m * k for m, k in items) / sum(k for _, k in items)


def paired_pair(a, b):
    """a, b: {pair: {battery: (MAPE, n)}}; mean over pairs of a - b, leave-one-protocol-out jackknife SE, wins"""
    if a is None or b is None:
        return None
    d = np.array([_pmape(a[s], lambda n: True) - _pmape(b[s], lambda n: True) for s in PAIRS])
    jk = []
    for j in BATCHES:
        keep = [s for s in PAIRS if j not in s.split(":")[1].split("+")]
        jk.append(np.mean([_pmape(a[s], lambda n: PROTO[n] != j) - _pmape(b[s], lambda n: PROTO[n] != j) for s in keep]))
    jk = np.array(jk)
    base = np.mean([_pmape(b[s], lambda n: True) for s in PAIRS])
    return dict(mean=float(d.mean()), se=float(np.sqrt((len(jk) - 1) / len(jk) * np.sum((jk - jk.mean()) ** 2))),
                wins=int((d < 0).sum()), n=len(d), rel=float(d.mean() / base))


# ------------------------------------------------------------------------------------------- formatting
def f2(x, bold=False):
    if x is None:
        return "--"
    s = f"{x:.2f}"
    return f"\\textbf{{{s}}}" if bold else s


def fdiff(c):
    if c is None:
        return "--"
    return f"${c['mean']:+.2f}\\pm{c['se']:.2f}$ ({c['wins']}/{c['n']})"


def fdiff2(c):
    """two cells: paired difference +- SE, and the number of cells/pairs won"""
    if c is None:
        return "-- & --"
    return f"${c['mean']:+.2f}\\pm{c['se']:.2f}$ & {c['wins']}"


def fparams(n):
    return "--" if not n else (f"{n / 1000:.1f}k" if n >= 1000 else str(n))


N_TREES = 500   # every tree model: HistGradientBoostingRegressor(max_iter=500), at most 31 leaves (paper, 'Estimator')
REF2 = "\\multicolumn{2}{c}{reference}"   # the paired-difference and won cells of the reference row


def fsize(src, m):
    """Params column: a network's trainable parameters; trees: their number; a blend: the network's and the trees"""
    if m.startswith("GBR:kNN"):
        return "none"
    if m.startswith("GBR"):
        return f"{N_TREES} trees"
    n = fparams(src.n_params(m))
    return f"{n} + trees" if m.startswith("HYB:") else n


def _eq(v, best):
    """bold when the value equals the best one as printed (two decimals)"""
    return v is not None and best is not None and round(v, 2) == round(best, 2)


def best_of(vals):
    v = [x for x in vals if x is not None]
    return min(v) if v else None


def springer_float(text):
    """every table as table*, its tabular scaled down to the text width when wider (the class's
    table environment does not accept adjustbox, and its single-column text width is only 31 pc)"""
    text = text.replace("\\begin{table}[", "\\begin{table*}[").replace("\\end{table}\n", "\\end{table*}\n")
    if "adjustbox" not in text:
        text = re.sub(r"(\\begin\{tabular\}\{[^}]*\})", r"\\begin{adjustbox}{max width=\\textwidth}\n\1", text,
                      count=1)
        text = text.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}", 1)
    return text


def write(name, lines):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name), "w").write(springer_float("\n".join(lines) + "\n"))


# PI-MTL's own numbers (Zhu et al., AAAI-26: Table 3, mean of Table 1's six protocols, mean of Table 2's 15 pairs)
PUBLISHED_PIMTL = dict(t3=1.09, t3r=1.17, t1=0.87, pr=2.76)


SRIC_NETS = ("ICPINN", "ICReg")


def ens_key(m):
    """the form in which a model was selected: 'ens' for the SRIC networks (seed ensemble; network candidates of the
    two rounds) and the blends (average of the seed ensemble and the trees, paper/hybrid_dev.py), 'single' (mean over
    the seeds of the single-run result) for the reproduced networks and every other model"""
    return "ens" if m.startswith(("HYB:",) + SRIC_NETS) else "single"


def is_net(m):
    """a network with seeds (not the trees, the 25-NN or a blend)"""
    return not m.startswith(("GBR:", "HYB:"))


def fdw(c):
    """paired difference +- SE with the number of cells or pairs won in parentheses"""
    return "--" if c is None else f"${c['mean']:+.2f}\\pm{c['se']:.2f}$ ({c['wins']})"


def fnet(single, ens, best, net):
    """MAPE cell: for a network the mean over the seeds of the single-run value with the seed ensemble's value in
    parentheses; the best value of the column bold wherever it appears"""
    a = f2(single, _eq(single, best))
    return a if not net or ens is None else f"{a} ({f2(ens, _eq(ens, best))})"


def all_record_results():
    with open(os.path.join(HERE, "results", "allrows.json")) as source:
        xjtu = json.load(source)
    with open(os.path.join(ROOT, "ext_study", "results", "allrows_ext.json")) as source:
        tju = json.load(source)
    return xjtu, tju


def table_allrows():
    xjtu, tju = (data["summary"] for data in all_record_results())
    models = [("Ours", "PI-MTL", 17), ("PINN", "PINN4SOH", 17), ("F17", "GBR, statistics and index", 17),
              ("SRICnoref", "GBR, no reference differences", 81), ("SRICq", "GBR, window total for curve", 35),
              ("SRIC", "SRIC-GBR", 161)]
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{SOH estimation on all finite feature records (MAPE, \%). CV averages cells; transfer "
             r"averages training pairs on XJTU and held-out conditions on TJU. All inputs include the cycle index. "
             r"The window total retains its reference difference. Networks: mean of three runs, using batch-specific "
             r"learning rates for TJU CV and XJTU learning rates for TJU transfer. Lowest error in each column in bold.}",
             r"\label{tab:allrows}", r"\small", r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{lrcccc}",
             r"\toprule", r" & & \multicolumn{2}{c}{XJTU} & \multicolumn{2}{c}{TJU} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}", r"Estimator & Inputs & CV & Transfer & CV & Transfer \\",
             r"\midrule"]
    rows = []
    for model, label, size in models:
        network = model in ("Ours", "PINN")
        tju_model = model if network else "GBR:" + model
        tju_transfer = model + "@f1" if network else tju_model
        rows.append([xjtu[model]["cv"]["cell_all"], xjtu[model]["pairs"]["all"],
                     tju[tju_model]["cv"]["cell_all"], tju[tju_transfer]["transfer"]["all"]])
    best = np.min(rows, axis=0)
    for (model, label, size), values in zip(models, rows):
        if model == "F17":
            lines.append(r"\midrule")
        scores = [f2(value, value == minimum) for value, minimum in zip(values, best)]
        lines.append(" & ".join([label, str(size), *scores]) + r" \\")
    write("allrows.tex", lines + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"])


def table_main(src: Source, models, proposed, name, caption, label, published=None, breaks=(), compact=False):
    """fixed split (Table 3 / Table 1 analogues), battery CV and cross-protocol pairs, with paired differences vs
    PI-MTL ('Ours'); networks: single runs (mean over the seeds) with the seed ensemble in parentheses.
    compact (legible type in the article's table, no scaling): without the parameter
    counts, the fixed-split RMSE and the cross-protocol MAPE (the column 'All' of Table tab:transfer), all still
    returned; the cross-protocol column keeps the paired difference to PI-MTL"""
    k = {m: ens_key(m) for m in models}
    cols = dict(t3=[src.t3(m, f"{k[m]}_MAPE") for m in models], t3r=[src.t3(m, f"{k[m]}_RMSE") for m in models],
                t1=[src.t1(m, f"{k[m]}_MAPE") for m in models], cv=[src.cv_mape(m, k[m]) for m in models],
                pr=[src.pair_mape(m, f"{k[m]}_MAPE") for m in models])
    ens = dict(t3=[src.t3(m, "ens_MAPE") if is_net(m) else None for m in models],
               t1=[src.t1(m, "ens_MAPE") if is_net(m) else None for m in models],
               cv=[src.cv_mape(m, "ens") if is_net(m) else None for m in models],
               pr=[src.pair_mape(m, "ens_MAPE") if is_net(m) else None for m in models])
    best = {c: best_of(v + ens.get(c, [])) for c, v in cols.items()}
    if compact:
        lines = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
                 "\\footnotesize", "\\setlength{\\tabcolsep}{3.3pt}", "\\begin{adjustbox}{max width=\\textwidth}",
                 "\\begin{tabular}{lccccc}", "\\toprule",
                 " & Fixed split & Single-prot. & \\multicolumn{2}{c}{Battery-level CV} & Cross-protocol \\\\",
                 "\\cmidrule(lr){2-2}\\cmidrule(lr){3-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-6}",
                 "Model & MAPE & MAPE & MAPE & $\\Delta$ vs PI-MTL & $\\Delta$ vs PI-MTL \\\\", "\\midrule"]
    else:
        lines = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\small",
             "\\setlength{\\tabcolsep}{4pt}", "\\begin{adjustbox}{max width=\\textwidth}",
             "\\begin{tabular}{lrccccccc}", "\\toprule",
             " & & \\multicolumn{2}{c}{Fixed split} & Single-prot. & "
             "\\multicolumn{2}{c}{Battery-level CV} & \\multicolumn{2}{c}{Cross-protocol} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
             "Model & Params & MAPE & RMSE & MAPE & MAPE & $\\Delta$ vs PI-MTL & MAPE & $\\Delta$ vs PI-MTL \\\\",
             "\\midrule"]
    out = {}
    for i, m in enumerate(models):
        if m in breaks:
            lines.append("\\midrule")
        c_cv = None if m == "Ours" else paired_cv(src.cv_pb(m, k[m]), src.cv_pb("Ours"))
        c_pr = None if m == "Ours" else paired_pair(src.pair_pb(m, k[m]), src.pair_pb("Ours"))
        nm = name_of(m) + (" (proposed)" if m == proposed else "")
        v = {c: cols[c][i] for c in cols}
        e = {c: ens[c][i] for c in ens}
        net = is_net(m)
        size = "" if compact else (f"{fsize(src, m)} & ")
        rmse = "" if compact else (f"{f2(v['t3r'], _eq(v['t3r'], best['t3r']))} & ")
        lines.append(f"{nm} & {size}{fnet(v['t3'], e['t3'], best['t3'], net)} & "
                     f"{rmse}{fnet(v['t1'], e['t1'], best['t1'], net)} & "
                     f"{fnet(v['cv'], e['cv'], best['cv'], net)} & {fdw(c_cv) if m != 'Ours' else 'reference'} & "
                     + ("" if compact else f"{fnet(v['pr'], e['pr'], best['pr'], net)} & ")
                     + f"{fdw(c_pr) if m != 'Ours' else 'reference'} \\\\")
        out[m] = dict(v, ens=e, cv_vs_Ours=c_cv, pair_vs_Ours=c_pr)
    if published:
        lines += ["\\midrule", f"PI-MTL as reported in \\cite{{zhu2026pimtl}}$^\\dagger$ & -- & {published['t3']:.2f} & "
                  f"{published['t3r']:.2f} & {published['t1']:.2f} & -- & -- & {published['pr']:.2f} & -- \\\\"]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table*}"]
    write(name, lines)
    return out


def table_protocols(src: Source, models, proposed, name, caption, label):
    """battery-CV MAPE per protocol (mean over the protocol's cells)"""
    vals = {m: [src.cv_proto(m, b) for b in BATCHES] for m in models}
    best = [best_of([vals[m][j] for m in models]) for j in range(len(BATCHES))]
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\small",
             "\\begin{tabular}{l" + "c" * len(BATCHES) + "}", "\\toprule",
             "Model & " + " & ".join(PROTO_TEX[b] for b in BATCHES) + " \\\\", "\\midrule"]
    for m in models:
        nm = name_of(m) + (" (proposed)" if m == proposed else "")
        lines.append(nm + " & " + " & ".join(f2(v, _eq(v, best[j])) for j, v in enumerate(vals[m]))
                     + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(name, lines)
    return vals


def table_ablation(src: Source, models, proposed, name, caption, label):
    """component ablation on the battery-level CV and the pairs, paired against the proposed model"""
    lines = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\footnotesize",
             "\\setlength{\\tabcolsep}{3.5pt}", "\\begin{adjustbox}{max width=\\textwidth}",
             "\\begin{tabular}{lrccrccr}", "\\toprule",
             " & & \\multicolumn{3}{c}{Battery-level CV} & \\multicolumn{3}{c}{Cross-protocol} \\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
             "Variant & Params & MAPE & $\\Delta$ vs proposed & won & MAPE & $\\Delta$ vs proposed & won \\\\",
             "\\midrule"]
    out = {}
    for m in models:
        k = ens_key(m)
        c_cv = None if m == proposed else paired_cv(src.cv_pb(m, k), src.cv_pb(proposed))
        c_pr = None if m == proposed else paired_pair(src.pair_pb(m, k), src.pair_pb(proposed))
        cvm, prm = src.cv_mape(m, k), src.pair_mape(m, f"{k}_MAPE")
        out[m] = dict(cv=cvm, cv_vs=c_cv, pair=prm, pair_vs=c_pr)
    best_cv, best_pr = best_of([o["cv"] for o in out.values()]), best_of([o["pair"] for o in out.values()])
    for m, o in out.items():
        lines.append(f"{name_of(m)} & {fsize(src, m)} & "
                     f"{f2(o['cv'], _eq(o['cv'], best_cv))} & {fdiff2(o['cv_vs']) if m != proposed else REF2} & "
                     f"{f2(o['pair'], _eq(o['pair'], best_pr))} & {fdiff2(o['pair_vs']) if m != proposed else REF2} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table*}"]
    write(name, lines)
    return out


def table_inputs(src: Source, models, proposed, name="inputs_lf.tex"):
    """the inputs of the trees on both datasets (leakage-free): XJTU battery-level CV (per-cell mean over the 55
    cells) and the 15 pairs, TJU battery-level CV (per-cell mean over the 130 cells) and the 11 leave-one-condition-
    out settings (ext_study/results/ext_summary.json), each with the paired difference to the proposed estimator"""
    tju = json.load(open(os.path.join(ROOT, "ext_study", "results", "ext_summary.json")))["lf"]["TJU (pooled)"]
    rows = {}
    for m in models:
        c_cv = None if m == proposed else paired_cv(src.cv_pb(m), src.cv_pb(proposed))
        c_pr = None if m == proposed else paired_pair(src.pair_pb(m), src.pair_pb(proposed))
        tc, tt = tju["cv"].get(m, {}), tju["transfer"].get(m, {})
        conv = lambda d: None if not d else dict(mean=d["mean"], se=d["se"], wins=d["won"], n=d["n"])  # noqa: E731
        rows[m] = dict(xcv=src.cv_mape(m), xcv_vs=c_cv, xpr=src.pair_mape(m), xpr_vs=c_pr,
                       tcv=tc.get("cell_mape"), tcv_vs=conv(tc.get("vs_sric")), ttr=tt.get("mape"),
                       ttr_vs=conv(tt.get("vs_sric")))
    best = {c: best_of([r[c] for r in rows.values()]) for c in ("xcv", "xpr", "tcv", "ttr")}
    lines = ["\\begin{table*}[t]", "\\centering",
             "\\caption{Inputs of the trees (leakage-free evaluation; the same untuned trees on every input). MAPE (\\%): "
             "battery-level CV, mean over the cells; XJTU cross-protocol, mean over the 15 pairs; TJU transfer, mean "
             "over the 11 held-out conditions. $\\Delta$: variant minus SRIC-GBR (positive: less accurate), $\\pm$ "
             "SE and scored rows (the filtered rows, not every finite record) as in Tables~\\ref{tab:main_lf} "
             "and~\\ref{tab:tju_lf}, with the cells, pairs or settings won by the "
             "variant in parentheses. Window charge: $Q(4.20\\,\\mathrm{V})-Q(3.80\\,\\mathrm{V})$ and its reference "
             "difference in place of the curve. Per TJU batch: Table~\\ref{tab:tju_ablation_lf}. "
             "Lowest MAPE per column and dataset in bold.}",
             "\\label{tab:inputs}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{adjustbox}{max width=\\textwidth}", "\\begin{tabular}{lcccc}", "\\toprule",
             " & \\multicolumn{2}{c}{Battery-level CV} & \\multicolumn{2}{c}{Across conditions} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
             "Input of the trees & MAPE & $\\Delta$ & MAPE & $\\Delta$ \\\\", "\\midrule"]
    # two panels (legible type without scaling): XJTU (CV, 15 pairs) above TJU (CV, 11 held-out
    # conditions)
    for title, cols in (("XJTU (across conditions: the 15 protocol pairs)", ("xcv", "xpr")),
                        ("TJU (across conditions: the 11 held-out conditions)", ("tcv", "ttr"))):
        if title.startswith("TJU"):
            lines.append("\\addlinespace")
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for m, r in rows.items():
            if m == proposed:
                lines.append("\\midrule")
            ref = "reference"
            lines.append(f"\\quad {INPUT_NAMES.get(m, name_of(m))} & "
                         + " & ".join(f"{f2(r[c], _eq(r[c], best[c]))} & {ref if m == proposed else fdw(r[c + '_vs'])}"
                                      for c in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table*}"]
    write(name, lines)
    return rows


INPUT_NAMES = {"GBR:F17": "17 inputs of PINN4SOH",
               "GBR:SRICstat": "SRIC without curve",
               "GBR:SRICq": "SRIC, window charge for curve",
               "GBR:SRICnoref": "SRIC without differences",
               "GBR:SRICnot": "SRIC without $t$",
               "GBR:SRIC": "SRIC (SRIC-GBR)"}


def table_learners(src: Source, models, proposed, name="learners_lf.tex"):
    """learners on the SRIC input (XJTU, leakage-free): the network candidates of the two selection rounds, their
    combinations with the trees, the reproduced networks with the reference differences of the statistics, and the
    trees on the reduced input, each paired against the proposed estimator in the form in which it was selected"""
    rows = {}
    for m in models:
        k = ens_key(m)
        net = is_net(m)
        rows[m] = dict(net=net, form=k,
                       t3=src.t3(m, "single_MAPE" if net else f"{k}_MAPE"), t3e=src.t3(m, "ens_MAPE") if net else None,
                       cv=src.cv_mape(m, "single" if net else k), cve=src.cv_mape(m, "ens") if net else None,
                       pr=src.pair_mape(m, "single_MAPE" if net else f"{k}_MAPE"),
                       pre=src.pair_mape(m, "ens_MAPE") if net else None,
                       cv_vs=None if m == proposed else paired_cv(src.cv_pb(m, k), src.cv_pb(proposed)),
                       pr_vs=None if m == proposed else paired_pair(src.pair_pb(m, k), src.pair_pb(proposed)))
    best = {c: best_of([r[c] for r in rows.values()] + [r[c + "e"] for r in rows.values()]) for c in ("cv", "pr")}
    lines = ["\\begin{table*}[t]", "\\centering",
             "\\caption{Learners on the SRIC input (XJTU, leakage-free evaluation; MAPE in \\% as in "
             "Table~\\ref{tab:main_lf}). Networks: mean of 3 single runs, seed ensemble in parentheses. $\\Delta$: "
             "learner minus SRIC-GBR, as in Table~\\ref{tab:inputs}, for the SRIC networks and blends in their "
             "selected form (seed ensemble; average of ensemble and trees), for the reproduced networks with "
             "reference differences of their single runs. Clipped inputs: test inputs clipped to the training range. "
             "Reduced: curve, its difference, the 8 constant-voltage statistics and $t$. Lowest MAPE per column in bold.}",
             "\\label{tab:learners}", "\\small", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{adjustbox}{max width=\\textwidth}", "\\begin{tabular}{lrcccc}", "\\toprule",
             " & & \\multicolumn{2}{c}{Battery-level CV} & \\multicolumn{2}{c}{Cross-protocol} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
             "Learner & Params & MAPE & $\\Delta$ vs SRIC-GBR & MAPE & $\\Delta$ vs SRIC-GBR \\\\", "\\midrule"]
    for m, r in rows.items():
        if m in ("Ours-d", "GBR:SRICcv", proposed):
            lines.append("\\midrule")
        nm = name_of(m) + (" (proposed)" if m == proposed else "")
        lines.append(f"{nm} & {fsize(src, m)} & {fnet(r['cv'], r['cve'], best['cv'], r['net'])} & "
                     f"{'reference' if m == proposed else fdw(r['cv_vs'])} & "
                     f"{fnet(r['pr'], r['pre'], best['pr'], r['net'])} & "
                     f"{'reference' if m == proposed else fdw(r['pr_vs'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table*}"]
    write(name, lines)
    return rows


def table_transfer_protocols(models, proposed, prot="lf", name="transfer_protocols_lf.tex"):
    """cross-protocol MAPE by the protocol of the test cells (paper/transfer_diag.py, 'test P'): mean over the 10 pairs
    that test protocol P"""
    res = json.load(open(os.path.join(HERE, "results", "transfer_diag.json"))).get(prot, {})
    shown = [m for m in models if m in res]
    best = [best_of([res[m][f"test {b}"][0] for m in shown]) for b in BATCHES]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Cross-protocol transfer by the protocol of the test cells (leakage-free evaluation): MAPE "
             "(\\%) of the test rows of each protocol, averaged over the 10 of the 15 pairs in which it is not a "
             "training protocol. The label (Table~\\ref{tab:labels}) is the discharge capacity at "
             "1C for 2C, 3C, R3 and RW, at 0.5C for Satellite and at the scheduled rate (0.5--5C) for R2.5. Networks: mean over the seeds of the single-run MAPE. Lowest "
             "value per column in bold.}",
             "\\label{tab:transfer_protocols}", "\\small", "\\begin{tabular}{l" + "c" * len(BATCHES) + "}",
             "\\toprule", "Model & " + " & ".join(PROTO_TEX[b] for b in BATCHES) + " \\\\", "\\midrule"]
    for m in shown:
        lines.append(name_of(m) + (" (proposed)" if m == proposed else "") + " & "
                     + " & ".join(f2(res[m][f"test {b}"][0], _eq(res[m][f"test {b}"][0], best[j]))
                                  for j, b in enumerate(BATCHES)) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(name, lines)
    return {m: {b: res[m][f"test {b}"][0] for b in BATCHES} for m in shown}


def table_uq(src: Source, models, proposed, name, caption, label):
    """Spearman correlation between an uncertainty score and the absolute error of the seed-ensemble prediction (trees:
    of their own prediction), and the relative risk at 80% coverage (mean absolute error of the 80% least uncertain
    samples / that of all; < 1 = informative; ic_study/summarize_ic.rel_risk): fixed split (all-dataset, 10 seeds),
    battery-level CV (mean over the 12 folds, 3 seeds) and cross-protocol pairs (mean over the 15 pairs)"""
    parts = ("fixed", "cv", "pair")

    def get(m, part, key):
        if part == "fixed":
            v = (src.fixed.get(m, {}).get("table3") or {}).get("all", {})
        else:
            d = (src.cv if part == "cv" else src.pair).get(m, {})
            v = d.get("all", {}) if d.get("complete") else {}
        return v.get(key)
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\small",
             "\\begin{tabular}{llcccccc}", "\\toprule",
             " & & \\multicolumn{2}{c}{Fixed split} & \\multicolumn{2}{c}{Battery-level CV} & "
             "\\multicolumn{2}{c}{Cross-protocol} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
             "Model & Score & Spearman & Rel. risk & Spearman & Rel. risk & Spearman & Rel. risk \\\\", "\\midrule"]
    out = {}
    fmt = lambda x, i: "--" if x is None else f"{x[i]:.2f}"  # noqa: E731
    tp = os.path.join(HERE, "results", "uq_trees_test.json")       # the trees' score (paper/uq_trees.py)
    if proposed.startswith("GBR:") and os.path.exists(tp):
        t = json.load(open(tp)).get(src.prot, {})
        v = {pt: t.get(f"{src.prot} {lab}", {}).get("disagreement")
             for pt, lab in zip(parts, ("fixed split", "battery CV", "pairs"))}
        out[f"{proposed}|disagreement"] = v
        lines.append(f"{name_of(proposed)} (proposed) & disagreement$^a$ & "
                     + " & ".join(f"{fmt(v[pt], 0)} & {fmt(v[pt], 1)}" for pt in parts) + " \\\\")
        lines.append("\\midrule")
    for m in models:
        for key, lab in (("spread_ens", "seed spread"), ("energy_ens", "DAGMM energy")):
            v = {pt: get(m, pt, key) for pt in parts}
            if all(x is None for x in v.values()):
                continue
            out[f"{m}|{key}"] = v
            lines.append(f"{name_of(m) + (' (proposed)' if m == proposed else '')} & {lab} & "
                         + " & ".join(f"{fmt(v[pt], 0)} & {fmt(v[pt], 1)}" for pt in parts) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(name, lines)
    return out


def table_sensitivity(name="sensitivity_lf.tex"):
    """SRIC-GBR refitted with other settings, one change at a time (paper/gbr_sensitivity.py; leakage-free)"""
    path = os.path.join(HERE, "results", "gbr_sensitivity.json")
    if not os.path.exists(path):
        return None
    res = json.load(open(path))
    src = Source("lf")
    ref = {k: f(m) for k, f, m in (("fixed", src.t3, "Ours"), ("cv", src.cv_mape, "Ours"), ("pairs", src.pair_mape, "Ours"))}
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Sensitivity of SRIC-GBR to its untuned settings (leakage-free evaluation, MAPE in \\%): one change "
             "from the proposed settings per row, except the two schedule rows, which change the number of iterations "
             "and the learning rate together (constant product); refitted on every setting after the test results "
             "were known, not used for selection. Battery-level CV: mean over the 55 cells. PI-MTL for reference.}", "\\label{tab:sensitivity}", "\\small",
             "\\begin{tabular}{lccc}", "\\toprule", "Settings & Fixed split & Battery-level CV & Cross-protocol \\\\",
             "\\midrule"]
    for v, r in res.items():
        r["cv_cell"] = float(np.mean(list(r["cv_per_battery"].values())))   # mean over the cells, as in the main table
        lines.append(f"{v[:1].upper() + v[1:]} & {r['fixed']:.2f} & {r['cv_cell']:.2f} & {r['pairs']:.2f} \\\\")
    lines += ["\\midrule", f"PI-MTL & {ref['fixed']:.2f} & {ref['cv']:.2f} & {ref['pairs']:.2f} \\\\",
              "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(name, lines)
    return res


def table_budget(name="budget.tex"):
    """article: contribution of voltage and current errors to the SRIC-GBR estimate (paper/sensor_error.py); for a
    signed error the larger value of the two signs"""
    res = json.load(open(os.path.join(HERE, "results", "sensor_error.json")))["scenarios"]
    rows = [("None", ["none"]), ("Voltage offset, 1 mV", ["V-1", "V+1"]), ("Voltage offset, 2 mV", ["V-2", "V+2"]),
            ("Voltage offset, 5 mV", ["V-5", "V+5"]), ("Voltage drift$^a$, 5 mV", ["dV-5", "dV+5"]),
            ("Current gain, 1\\%", ["I-1.0", "I+1.0"]), ("Current gain drift$^a$, 1\\%", ["dI-1.0", "dI+1.0"]),
            ("Voltage noise, 0.1 mV", ["nV0.1"]), ("Voltage noise, 0.2 mV", ["nV0.2"]),
            ("Voltage noise, 0.5 mV", ["nV0.5"]), ("Voltage noise, 1 mV", ["nV1.0"]), ("Current noise, 0.1\\%", ["nI0.1"])]
    top = lambda keys, m, t, k: max(res[s][m][t][k] for s in keys)  # noqa: E731
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Contribution of voltage and current errors to the SOH estimate on XJTU. Errors of 2 mV in voltage or 1\\% in "
             "current change the estimate by no more than a third of its residual SD of 1.20\\%. RMS change: root-mean-square change of "
             "the estimate relative to the original records, in \\% SOH. For signed errors, the larger value of the two signs. "
             "$^a$Error present only after the tenth record. Noise: SD per sample, mean of three realisations.}",
             "\\label{tab:budget}", "\\small", "\\begin{tabular}{lccccc}", "\\toprule",
             " & \\multicolumn{3}{c}{SRIC-GBR} & \\multicolumn{2}{c}{MAPE of other inputs, CV (\\%)} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
             "Added error & RMS change, CV & MAPE, CV (\\%) & MAPE, transfer (\\%) & No reference & Window total \\\\", "\\midrule"]
    for i, (label, keys) in enumerate(rows):
        if i in (1, 7):
            lines.append("\\addlinespace")
        lines.append(" & ".join([label, f2(top(keys, "SRIC", "cv", "rms_change")),
                                 f2(top(keys, "SRIC", "cv", "mape")), f2(top(keys, "SRIC", "transfer", "mape")),
                                 f2(top(keys, "SRICnoref", "cv", "mape")), f2(top(keys, "SRICq", "cv", "mape"))]) + " \\\\")
    write(name, lines + ["\\bottomrule", "\\end{tabular}", "\\end{table}"])


def table_sensor(name="sensor.tex"):
    """errors in the voltage and current records of the XJTU test cells (paper/sensor_error.py)"""
    res = json.load(open(os.path.join(HERE, "results", "sensor_error.json")))["scenarios"]
    models = ("SRIC", "SRICnoref", "SRICq", "F17")
    groups = [("", [("No added error", "none")]),
              ("Voltage offset, whole record", [(f"${v:+d}$\\,mV", f"V{v:+d}") for v in (-5, -2, -1, 1, 2, 5)]),
              ("Voltage offset after the tenth record", [(f"${v:+d}$\\,mV", f"dV{v:+d}") for v in (-5, -2, 2, 5)]),
              ("Current gain error, whole record", [(f"${g:+.1f}$\\%", f"I{g:+.1f}") for g in (-1, -0.5, -0.1, 0.1, 0.5, 1)]),
              ("Current gain error after the tenth record", [(f"${g:+.1f}$\\%", f"dI{g:+.1f}") for g in (-1, -0.5, 0.5, 1)]),
              ("Voltage noise (SD)", [(f"{v}\\,mV", f"nV{v}") for v in (0.1, 0.2, 0.5, 1.0)]),
              ("Current noise (SD)", [("0.1\\%", "nI0.1")])]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Errors added to the raw records of the XJTU test cells, trees unchanged (MAPE in \\%, all finite "
             "records). Bias: mean change of the SRIC-GBR estimate in the CV, in \\% of the SOH. Noise: mean of three "
             "realisations.}", "\\label{tab:sensor}", "\\small", "\\begin{tabular}{lrcccccccc}", "\\toprule",
             " & & \\multicolumn{4}{c}{Battery-level CV} & \\multicolumn{4}{c}{Cross-protocol} \\\\",
             "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
             "Error & Bias & SRIC-GBR & No ref. & Window total & 17 inputs & SRIC-GBR & No ref. & Window total & 17 inputs \\\\",
             "\\midrule"]
    for title, rows in groups:
        if title:
            lines += ["\\addlinespace", f"\\multicolumn{{10}}{{l}}{{\\emph{{{title}}}}} \\\\"]
        for label, key in rows:
            r = res[key]
            bias = "" if key == "none" else f"${r['SRIC']['cv']['bias']:+.2f}$"
            lines.append(" & ".join([("\\quad " if title else "") + label, bias]
                                    + [f2(r[m][t]["mape"]) for t in ("cv", "transfer") for m in models]) + " \\\\")
    write(name, lines + ["\\bottomrule", "\\end{tabular}", "\\end{table}"])


def table_dev(candidates, name="dev.tex", forms=None):
    """first round of the selection: dev scores (mean over the 7 dev settings of the 3-seed mean dev MAPE; GBR: one fit)
    of the candidates and of the reproduction's dev-selected models, as the round was run (the earlier construction of
    the dev cells' reference: rows of the whole-life 3-sigma filter) and recomputed with the causal reference
    (ic_study/causal_ref.py; leakage-free evaluation, which decides)"""
    sys.path.insert(0, os.path.join(ROOT, "ic_study"))
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import select_ic
    dev_settings = select_ic.DEV
    rj = lambda f: json.load(open(os.path.join(HERE, "results", f)))  # noqa: E731
    g_run, g_now = rj("gbr_dev_archived.json"), rj("gbr_dev.json")
    h_run, h_now = rj("hybrid_dev_archived.json"), rj("hybrid_dev.json")
    t_now = rj("transfer_dev.json")
    cols = {"lf_run": ("lf", g_run, h_run), "lf_now": ("lf", g_now, h_now), "pp_run": ("pp", g_run, h_run)}
    out = {}
    for col, (prot, g, h) in cols.items():
        sel = load(f"selected_icdev{SUFFIX[prot]}.json")
        ref = select_ic.reference(f"icdev{SUFFIX[prot]}")
        o = {m: (ref[m]["mape"] if m in ref else None) for m in REPRO}   # no reference: identical in both columns
        for m in candidates:
            if m.startswith("GBR:"):
                o[m] = float(np.mean([g[NORM[prot]][s][m[4:]]["MAPE"] for s in dev_settings]))
            elif col.endswith("_now"):
                o[m] = t_now.get(prot, {}).get(m, {}).get("single", {}).get("ID")
            else:
                e = sel.get(m, {})
                o[m] = e.get("dev_mape") if e.get("complete_grid") and not e.get("open_edges") else None
        if forms:
            for key in ("ens", "hybrid"):
                o[f"form:{key}"] = h.get(f"{prot}|{forms[0]}|{forms[1]}", {}).get("score", {}).get(key)
        out[col] = o
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{First round of the selection: development-split score (mean over the seven in-distribution dev "
             "settings of the three-seed mean dev MAPE, \\%; trees: one fit) of the candidates and of the reproduced "
             "models, and the two further forms of the best network (3-seed ensembles). As run: with the dev cells' "
             "reference taken from the rows kept by the whole-life 3$\\sigma$ filter; causal reference: recomputed with "
             "the reference used for the main test comparisons (Section~\\ref{sec:sric}); the reproduced models use no "
             "reference. Test cells are not used in computing the listed scores. Lowest value per column in bold.}",
             "\\label{tab:dev}", "\\small",
             "\\begin{tabular}{lccc}", "\\toprule",
             " & \\multicolumn{2}{c}{Training-cell scaling} & PINN4SOH scaling \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-4}",
             "Model & as run & causal reference & as run \\\\", "\\midrule"]
    best = {c: best_of(list(out[c].values())) for c in out}
    cell = lambda c, k: f2(out[c][k], _eq(out[c][k], best[c]))  # noqa: E731
    for m in REPRO + candidates:
        if m == candidates[0]:
            lines.append("\\midrule")
        lines.append(f"{name_of(m)} & {cell('lf_run', m)} & {cell('lf_now', m)} & {cell('pp_run', m)} \\\\")
    if forms:
        lines.append("\\midrule")
        for key, lab in (("ens", "seed ensemble"), ("hybrid", "+ GBR, average")):
            k = f"form:{key}"
            lines.append(f"{NAMES.get(forms[0], forms[0])}, {lab} & {cell('lf_run', k)} & {cell('lf_now', k)} & "
                         f"{cell('pp_run', k)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(name, lines)
    return out


def table_transfer_dev(name="dev_transfer.tex", variant=""):
    """the revised selection (paper/transfer_dev.py): in-distribution dev score (ID), dev cross-protocol pairs (TR) and
    S = (ID + TR) / 2 of every candidate form, both protocols (the decision uses the leakage-free S); variant '' = the
    causal reference of the dev cells (as the main test comparisons), '_archived' = as the round was run"""
    p = os.path.join(HERE, "results", f"transfer_dev{variant}.json")
    if not os.path.exists(p):
        return None
    res = json.load(open(p))
    forms = [("ens", "seed ensemble"), ("ens_clip", "seed ensemble, clipped inputs"), ("hybrid", "+ GBR, average"),
             ("hybrid_clip", "clipped inputs + GBR, average")]
    nets = [m for m in ("ICReg-d", "ICPINN-d", "ICReg-dh", "ICPINN-dh") if m in res.get("lf", {})]
    rows = []
    for m in nets:
        for f, lab in forms:
            rows.append((f"{NAMES.get(m, m)}, {lab}", f"{m}|{f}", m, f))
    gdev = json.load(open(os.path.join(HERE, "results", f"gbr_dev{variant}.json")))
    gpair = json.load(open(os.path.join(HERE, "results", f"gbr_dpair{variant}.json")))
    for inp in ("SRIC", "SRICcv"):
        for prot in ("lf", "pp"):
            idv = float(np.mean([v[inp]["MAPE"] for v in gdev[NORM[prot]].values()]))
            trv = float(np.mean([v[inp]["MAPE"] for v in gpair[NORM[prot]].values()]))
            res.setdefault(prot, {}).setdefault(f"GBR:{inp}", {})["gbr"] = dict(ID=idv, TR=trv, S=0.5 * idv + 0.5 * trv)
        rows.append((NAMES[f"GBR:{inp}"], f"GBR:{inp}|gbr", f"GBR:{inp}", "gbr"))
    lfS = {key: res["lf"][m][f]["S"] for _, key, m, f in rows if res.get("lf", {}).get(m, {}).get(f)}
    sel = min(lfS, key=lfS.get)
    assert variant or sel == res.get("selected", {}).get("lf", {}).get("candidate"), sel
    if variant:
        cap = ("Second round of the selection as it was run (training-cell scaling), with the dev cells' reference "
               "taken from the rows kept by the whole-life 3$\\sigma$ filter (Table~\\ref{tab:dev_transfer}: "
               "recomputed with the causal reference): ID, TR and $S$ as in Table~\\ref{tab:dev_transfer}, in "
               "\\%. Lowest value per column in bold.")
        label = "tab:dev_transfer_asrun"
    else:
        cap = ("Second round of the selection on the dev cells (leakage-free evaluation): in-distribution dev score "
               "(ID, mean over the seven dev settings), mean MAPE over the 15 protocol pairs evaluated on the dev "
               "cells (TR) and $S=(\\mathrm{ID}+\\mathrm{TR})/2$, in \\%; networks: 3-seed ensembles; causal "
               "reference of the dev cells, as for the main test comparisons. The final estimator is the candidate with the "
               "lowest $S$; lowest value per column in bold. The scores as run: Table~\\ref{tab:dev_transfer_asrun}.")
        label = "tab:dev_transfer"
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{cap}}}", f"\\label{{{label}}}", "\\small",
             "\\begin{tabular}{lccc}", "\\toprule", "Candidate & ID & TR & $S$ \\\\", "\\midrule"]
    out = {"selected": sel, "n_candidates": len(lfS)}
    for lab, key, m, f in rows:
        out[key] = {prot: res.get(prot, {}).get(m, {}).get(f) for prot in ("lf", "pp")}
    best = {k: best_of([out[key]["lf"][k] for _, key, _, _ in rows if out[key]["lf"]]) for k in ("ID", "TR", "S")}
    for lab, key, m, f in rows:
        v = out[key]["lf"]
        cells = [f2(None if v is None else v[k], bold=v is not None and _eq(v[k], best[k])) for k in ("ID", "TR", "S")]
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(name, lines)
    return out


def _transfer_dev_labels():
    """(key, row label) of the candidates of the second round, in the order of Table tab:dev_transfer"""
    forms = [("ens", "seed ensemble"), ("ens_clip", "seed ensemble, clipped inputs"), ("hybrid", "+ GBR, average"),
             ("hybrid_clip", "clipped inputs + GBR, average")]
    out = [(f"{m}|{f}", f"{NAMES.get(m, m)}, {lab}") for m in ("ICReg-d", "ICPINN-d", "ICReg-dh", "ICPINN-dh")
           for f, lab in forms]
    return out + [(f"GBR:{inp}|gbr", NAMES[f"GBR:{inp}"]) for inp in ("SRIC", "SRICcv")]


def table_ref_rule(name="ref_rule.tex"):
    """the test cells' reference rule (paper/ref_rule_dev.py on the dev cells; paper/gbr_baselines.py --tag on the test
    cells): SRIC-GBR under each declared rule and the earlier whole-life construction, leakage-free evaluation"""
    rd = json.load(open(os.path.join(HERE, "results", "ref_rule_dev.json")))
    rules = [("online", "running 3$\\sigma$ filter (selected)", ""), ("first10", "first 10 recorded cycles", "_first10"),
             ("median", "median of the first 10 recorded cycles", "_median"),
             ("archived", "whole-life 3$\\sigma$ filter (not causal)", "_archived")]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Reference of the test cells: SRIC-GBR (training-cell scaling, MAPE in \\%) with the three "
             "causal rules declared before the selection (the fixed-split test result of the mean of the first ten recorded cycles was then known) and "
             "with the earlier construction, whose reference used the rows kept by the 3$\\sigma$ filter over the "
             "cell's whole recorded life. The rule was selected by the dev criterion $S$ (lowest of the causal rules in "
             "bold); the test results of every rule are reported.}",
             "\\label{tab:ref_rule}", "\\small", "\\begin{tabular}{lccccc}", "\\toprule",
             " & Dev & Fixed split & Single-prot. & Battery-level CV & Cross-protocol \\\\", "\\midrule",
             "Reference rule & $S$ & MAPE & MAPE & MAPE & MAPE \\\\", "\\midrule"]
    out = {}
    causal = [r for r, _, _ in rules if r != "archived"]
    best = min(causal, key=lambda r: rd[r]["train-stats"]["SRIC"]["S"])
    for r, lab, tag in rules:
        g = json.load(open(os.path.join(HERE, "results", f"gbr_baselines{tag}.json")))[NORM["lf"]]
        fixed = g["all"]["SRIC"]["MAPE"]
        single = float(np.mean([g[s]["SRIC"]["MAPE"] for s in SINGLE]))
        per = defaultdict(list)                       # battery-level CV: mean over the cells, as in the main table
        for s in CVS:
            for n, (sa, k) in g[s]["SRIC"]["per_battery"].items():
                per[n].append(100 * sa / k)
        cvm = float(np.mean([np.mean(v) for v in per.values()]))
        prm = float(np.mean([g[s]["SRIC"]["MAPE"] for s in PAIRS]))
        S = rd[r]["train-stats"]["SRIC"]["S"]
        out[r] = dict(S=S, fixed=fixed, single=single, cv=cvm, pair=prm)
        if r == "archived":
            lines.append("\\midrule")
        lines.append(f"{lab[:1].upper() + lab[1:]} & {f2(S, r == best)} & {fixed:.2f} & {single:.2f} & {cvm:.2f} & "
                     f"{prm:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(name, lines)
    return out


def table_transfer_diag(models, proposed, prot="lf", name="transfer_lf.tex"):
    """cross-protocol pairs split by charge current and by life (paper/transfer_diag.py)"""
    p = os.path.join(HERE, "results", "transfer_diag.json")
    if not os.path.exists(p):
        return None
    res = json.load(open(p)).get(prot, {})
    keys = ["all", "current seen", "current unseen", "life within", "life beyond"]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Where cross-protocol transfer fails (leakage-free evaluation, filtered rows, 15 pairs; MAPE in \\%): test rows of "
             "cells charged at a current present (seen) or absent (unseen) in the two training protocols (4\\,A: 2C, "
             "R2.5, R3, Satellite; 6\\,A: 3C, RW), and rows whose cycle index is within or beyond the largest of the "
             "training cells; mean over the pairs with such rows (14, 7, 15 and 10). All: the cross-protocol MAPE of "
             "Table~\\ref{tab:main_lf}. 25-NN: as in Table~\\ref{tab:main_lf} ($^a$from the training protocol with the "
             "test cell's charge current, or all training rows if none has it). Networks: single runs, seed ensemble "
             "in parentheses; + GBR: average of the seed ensemble and the trees. Lowest value per column in bold.}",
             "\\label{tab:transfer}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{lccccc}",
             "\\toprule",
             " & & \\multicolumn{2}{c}{Charge current} & \\multicolumn{2}{c}{Cycle index} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}", "Model & All & seen & unseen & within & beyond \\\\", "\\midrule"]
    shown = [m for m in models if m in res]
    ens = {m: res.get(f"{m}+ens") if is_net(m) else None for m in shown}
    best = {k: best_of([res[m][k][0] for m in shown if k in res[m]]
                       + [e[k][0] for e in ens.values() if e and k in e]) for k in keys}
    def label(m):
        """variants of a network shown above it (clipped inputs, + GBR) indented under its name (shorter rows)"""
        base = m[4:].split("+", 1)[0] if m.startswith("HYB:") else m
        base = base[:-5] if base.endswith("-clip") else base
        full = name_of(m) + (" (proposed)" if m == proposed else "")
        if base != m and base in shown and full.startswith(name_of(base)):
            return "\\quad " + full[len(name_of(base)):].lstrip(", ")
        return full

    for i, m in enumerate(shown):
        if i and shown[i - 1].startswith("GBR:kNN") and not m.startswith("GBR:kNN"):
            lines.append("\\midrule")          # the cycle-count controls above the trained models
        lines.append(f"{label(m)} & "
                     + " & ".join(fnet(res[m][k][0], ens[m][k][0] if ens[m] else None, best[k], is_net(m))
                                  if k in res[m] else "--" for k in keys) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(name, lines)
    return {m: dict(res[m], ens=ens[m]) for m in shown}


def table_pairs(src: Source, proposed, name="pairs_lf.tex"):
    """per-pair cross-protocol MAPE (leakage-free evaluation): PI-MTL, the trees on the 17
    statistics, SRIC-GBR and its paired difference to PI-MTL, and the two tree variants on parts of the SRIC input"""
    cols = ["Ours", "GBR:F17", proposed, "GBR:SRICq", "GBR:SRICnoref"]
    pb = {m: src.pair_pb(m) for m in cols}
    if any(v is None for v in pb.values()):
        return None
    a4 = {"2C", "R2.5", "R3", "satellite"}
    val = {m: {s: _pmape(pb[m][s], lambda n: True) for s in PAIRS} for m in cols}
    # heterogeneity of the per-pair gain over PI-MTL; the median of the per-pair differences,
    # the share of the summed difference from the three largest gains, and the leave-one-protocol-out means (the
    # replicates of the jackknife SE of paired_pair: pairs without protocol j, test cells of protocol j left out;
    # the latter also in the caption)
    dd = {s: val[proposed][s] - val["Ours"][s] for s in PAIRS}
    top3 = sorted(dd, key=dd.get)[:3]
    loo = {j: float(np.mean([_pmape(pb[proposed][s], lambda n, j=j: PROTO[n] != j)
                             - _pmape(pb["Ours"][s], lambda n, j=j: PROTO[n] != j)
                             for s in PAIRS if j not in s.split(":")[1].split("+")])) for j in BATCHES}
    loo_txt = ", ".join(f"{j.replace('satellite', 'Satellite')} ${v:+.2f}$" for j, v in loo.items())
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Cross-protocol MAPE (\\%) per pair in the leakage-free evaluation: trained on the training "
             "cells of two protocols, tested on the test cells of the other four. PI-MTL: mean over the seeds of the "
             "single-run MAPE; trees: one fit. $\\Delta$: SRIC-GBR minus PI-MTL. Charge: the trees with the window "
             "charge $Q(4.20\\,\\mathrm{V})-Q(3.80\\,\\mathrm{V})$ and its reference difference in place of the IC "
             "curve; no $\\Delta$: the trees on the curve, the 16 statistics and the cycle index without reference "
             "differences. $^u$Both training protocols charge at the same current, so the test cells charged at the "
             "other current see an unseen current. Median: of each column; under $\\Delta$ the median of the per-pair "
             "differences. Mean $\\Delta$ with one protocol left out (its pairs and its test cells): " + loo_txt + ". "
             "Lowest value per row in bold. Every seed's single run and the seed ensemble of each "
             "reproduced network per pair: \\texttt{paper/results/pair\\_seeds\\_lf.csv} in the code repository.}",
             "\\label{tab:pairs_lf}", "\\small", "\\begin{tabular}{lcccccc}", "\\toprule",
             " & & Trees on & & & \\multicolumn{2}{c}{SRIC-GBR variants} \\\\", "\\cmidrule(lr){6-7}",
             "Training protocols & PI-MTL & 16 stat.\\ + $t$ & SRIC-GBR & $\\Delta$ & charge & no $\\Delta$ \\\\",
             "\\midrule"]
    for s in PAIRS:
        pa, pb_ = s[5:].split("+")
        one_current = {pa, pb_} <= a4 or {pa, pb_} == {"3C", "RW"}
        lab = f"{pa} + {pb_}".replace("satellite", "Satellite") + ("$^u$" if one_current else "")
        best = best_of([val[m][s] for m in cols])
        cells = [f2(val[m][s], bold=_eq(val[m][s], best)) for m in cols]
        d = val[proposed][s] - val["Ours"][s]
        lines.append(f"{lab} & {cells[0]} & {cells[1]} & {cells[2]} & ${d:+.2f}$ & {cells[3]} & {cells[4]} \\\\")
    mean = {m: float(np.mean([val[m][s] for s in PAIRS])) for m in cols}
    med = {m: float(np.median([val[m][s] for s in PAIRS])) for m in cols}
    d = mean[proposed] - mean["Ours"]
    lines += ["\\midrule", "Mean & " + " & ".join(f2(mean[m]) for m in cols[:3]) + f" & ${d:+.2f}$ & "
              + " & ".join(f2(mean[m]) for m in cols[3:]) + " \\\\",
              "Median & " + " & ".join(f2(med[m]) for m in cols[:3]) + f" & ${float(np.median(list(dd.values()))):+.2f}$ & "
              + " & ".join(f2(med[m]) for m in cols[3:]) + " \\\\",
              "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(name, lines)
    return dict(per_pair=val, mean=mean, median=med,
                delta=dict(per_pair=dd, median=float(np.median(list(dd.values()))), top3=top3,
                           top3_share=float(sum(dd[s] for s in top3) / sum(dd.values())), leave_one_protocol_out=loo))


def table_labels(name="labels.tex"):
    """what the SOH label measures, per XJTU cycling protocol and per TJU batch (cell counts from the data lists)"""
    import collections
    sys.path.insert(0, os.path.join(ROOT, "ext_study"))
    import ext_data as D
    n_x = collections.Counter(b["batch"] for b in list_batteries())
    n_t = collections.Counter(b["group"] for b in D.BATS.values())
    meas, interp = "measured, every cycle", "interpolated between capacity tests"
    rows = [("XJTU 2C", n_x["2C"], "4\\,A", meas, "1C"), ("XJTU 3C", n_x["3C"], "6\\,A", meas, "1C"),
            ("XJTU R2.5", n_x["R2.5"], "4\\,A", meas, "0.5, 1, 2, 3 or 5C (scheduled)"),
            ("XJTU R3", n_x["R3"], "4\\,A", interp, "1C (capacity tests)"),
            ("XJTU RW", n_x["RW"], "6\\,A", interp, "1C (capacity tests)"),
            ("XJTU Satellite", n_x["satellite"], "4\\,A", interp, "0.5C (capacity tests)"),
            ("TJU NCA", n_t["TJU-NCA"], "0.25, 0.5 or 1C; 25--45\\,$^\\circ$C", meas, "1C"),
            ("TJU NCM", n_t["TJU-NCM"], "0.5C; 25--45\\,$^\\circ$C", meas, "1C"),
            ("TJU NCM+NCA", n_t["TJU-NCMNCA"], "0.5C; 25\\,$^\\circ$C", meas, "1, 2 or 4C")]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{The SOH label: discharge capacity divided by the nominal capacity, measured in every cycle or "
             "interpolated between periodic full-discharge capacity tests, and the discharge rate at which it is "
             "measured. Charge: the nominal CC current of the protocol (RW battery 1 is charged at 2\\,A in its first "
             "ten recorded cycles; Section~\\ref{si:rw1}).}", "\\label{tab:labels}", "\\small", "\\begin{tabular}{lrlll}", "\\toprule",
             "Cells & $n$ & Charge (CC phase, nominal) & SOH label & Discharge of the label \\\\", "\\midrule"]
    lines += [f"{a} & {b} & {c} & {d} & {e} \\\\" for a, b, c, d, e in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(name, lines)
    return {r[0]: r[1] for r in rows}


def table_subwindow(name="subwindow.tex"):
    """grouped permutation importance of the IC-curve bins of SRIC-GBR (paper/subwindow_importance.py)"""
    path = os.path.join(HERE, "results", "subwindow_importance.json")
    if not os.path.exists(path):
        return None
    res = json.load(open(path))["summary"]
    chans = [("Q", "$Q$"), ("dQ/dV", "d$Q$/d$V$"), ("dQ", "$\\Delta Q$"), ("d(dQ/dV)", "$\\Delta$d$Q$/d$V$")]
    wins = ["3.80-3.90", "3.90-4.00", "4.00-4.10", "4.10-4.20"]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Voltage bins used by SRIC-GBR (leakage-free evaluation): the model's reliance on the bins, measured "
             "as the increase of the test MAPE (percentage points) when the bins of one channel in one sub-window are "
             "permuted jointly across the test rows (5 repeats), mean over the settings (XJTU: 12 CV folds and 15 protocol pairs; TJU: 12 CV folds). $Q$: "
             "charge accumulated from 3.80\\,V, so that its last sub-window holds the window charge; $\\Delta$: "
             "difference to the causal early-life reference. MAPE of a setting: the unpermuted test MAPE, mean over "
             "its folds or pairs of the row-weighted MAPE (the article's battery-level CV results weight the cells equally). Largest "
             "value per setting in bold.}",
             "\\label{tab:subwindow}", "\\small", "\\begin{tabular}{llcccc}", "\\toprule",
             "Setting (MAPE) & Channel & 3.80--3.90\\,V & 3.90--4.00\\,V & 4.00--4.10\\,V & 4.10--4.20\\,V \\\\",
             "\\midrule"]
    for i, (kind, v) in enumerate(res.items()):
        imp = v["importance"]
        top = max(imp.values())
        if i:
            lines.append("\\addlinespace")
        for j, (c, lab) in enumerate(chans):
            vals = [0.0 if abs(imp[f"{c}|{w}"]) < 0.005 else imp[f"{c}|{w}"] for w in wins]
            cells = [f2(x, bold=round(x, 2) == round(top, 2)).replace("-", "$-$", 1) for x in vals]
            head = f"{kind} ({v['base']:.2f}\\%)" if j == 0 else ""
            lines.append(f"{head} & {lab} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(name, lines)
    return res


def causal_train(prot="lf"):
    """SRIC-GBR (full and reduced input) with the running reference rule of the test cells applied to the training
    cells as well (gbr_baselines.py --tag causaltrain), against the article's construction: fixed split, mean over the
    single-protocol settings, CV (mean over the cells) and the 15 pairs"""
    alt = json.load(open(os.path.join(HERE, "results", "gbr_baselines_causaltrain.json")))[NORM[prot]]
    base = gbr()[NORM[prot]]

    def agg(d, inp):
        per = defaultdict(list)
        for st in CVS:
            for n, (sa, k) in d[st][inp]["per_battery"].items():
                per[n].append(100 * sa / k)
        return dict(t3=d["all"][inp]["MAPE"], t1=float(np.mean([d[st][inp]["MAPE"] for st in SINGLE])),
                    cv=float(np.mean([np.mean(v) for v in per.values()])),
                    pair=float(np.mean([d[st][inp]["MAPE"] for st in PAIRS])))
    return {inp: dict(causal_train=agg(alt, inp), article=agg(base, inp)) for inp in ("SRIC", "SRICcv")}


def selection_weight(dt):
    """range of the transfer weight w for which the second-round winner keeps the lowest S_w = (1-w) ID + w TR among
    the leakage-free candidates of Table tab:dev_transfer (the criterion used w = 1/2)"""
    cand = {k: v["lf"] for k, v in dt.items() if isinstance(v, dict) and v.get("lf")}
    win = dt["selected"]
    ws = np.linspace(0, 1, 10001)
    lowest = [min(cand, key=lambda k: (1 - w) * cand[k]["ID"] + w * cand[k]["TR"]) == win for w in ws]
    keep = ws[np.array(lowest)]
    return dict(selected=win, w_min=float(keep.min()), w_max=float(keep.max()), contiguous=bool(
        np.all(np.diff(np.flatnonzero(lowest)) == 1)))


def leak_common_rows():
    """the 25-NN on the scaled cycle index alone, all-dataset fixed split, scored under both scalings on the test rows
    that both keep (the per-battery filter also screens the label); 'MAPE_common_train': refitted on the training rows
    that both keep as well, so that only the scaling differs"""
    raw = json.load(open(os.path.join(HERE, "results", "raw", "gbr_baselines_pred.json")))
    out, rows = {}, {}
    for norm in NORM.values():
        g = raw[norm]["all"]["kNN_t"]
        rows[norm] = {(g["names"][b], int(c)): i for i, (b, c) in enumerate(zip(g["battery"], g["cycle"]))}
    common = sorted(set(rows["min-max"]) & set(rows["train-stats"]))
    from gbr_baselines import fit_knn
    from mtlsoh.data import build_split
    sps = {norm: build_split("all", normalization=norm) for norm in NORM.values()}
    keys = lambda d: [(d.names[b], int(c)) for b, c in zip(d.battery, d.cycle)]  # noqa: E731
    ctrain = set(keys(sps["min-max"]["train_all"])) & set(keys(sps["train-stats"]["train_all"]))
    for prot, norm in NORM.items():
        g = raw[norm]["all"]["kNN_t"]
        sp = sps[norm]
        lab = {(sp["test"].names[b], int(c)): float(y) for b, c, y in zip(sp["test"].battery, sp["test"].cycle,
                                                                          sp["test"].y1)}
        p = np.array([g["pred"][rows[norm][k]] for k in common])
        y = np.array([lab[k] for k in common])
        out[prot] = dict(MAPE=float(100 * np.mean(np.abs(p - y) / y)), n_rows=len(rows[norm]))
        tr, te = sp["train_all"], sp["test"]
        keep = np.array([k in ctrain for k in keys(tr)])
        pc = fit_knn(tr.x1[keep][:, [16]].astype(np.float64), tr.y1[keep].astype(np.float64),
                     te.x1[:, [16]].astype(np.float64))     # column 16: t (paper/gbr_baselines.py, 'kNN_t')
        at = {k: i for i, k in enumerate(keys(te))}
        pc = np.array([pc[at[k]] for k in common])
        out[prot]["MAPE_common_train"] = float(100 * np.mean(np.abs(pc - y) / y))
    out["n_common"] = len(common)
    out["n_common_train"] = len(ctrain)
    return out


def table_seeds(src, name="seeds_lf.tex"):
    """seed variability of the reproduced networks on the all-dataset fixed split (leakage-free; 10 seeds): mean, SD
    and range of the single-run test MAPE (results/runs/table3_lf.csv) and the MAPE of the seed ensemble"""
    import csv
    runs = {}
    for r in csv.DictReader(open(os.path.join(ROOT, "results", "runs", "table3_lf.csv"))):
        if r["failed"] == "False" and r["setting"] == "all":
            runs.setdefault(r["model"], []).append(100 * float(r["MAPE"]))
    out, lines = {}, []
    for m in REPRO:
        v = np.array(runs[m])
        t3 = src.fixed[m]["table3"]["all"]
        assert len(v) == src.fixed[m]["table3"]["n"] and abs(v.mean() - t3["single_MAPE"]) < 1e-9
        out[m] = dict(n=len(v), mean=float(v.mean()), sd=float(v.std(ddof=1)), min=float(v.min()),
                      max=float(v.max()), ens=t3["ens_MAPE"])
        o = out[m]
        lines.append(f"{NAMES.get(m, m)} & {o['n']} & {o['mean']:.2f} & {o['sd']:.2f} & {o['min']:.2f}--{o['max']:.2f} "
                     f"& {o['ens']:.2f} \\\\")
    sric = src.gbr.get("all", {}).get("SRIC", {}).get("MAPE")
    tab = ["\\begin{table*}[t]", "\\centering",
           "\\caption{Seed variability of the reproduced networks on the all-dataset fixed split of XJTU (leakage-free "
           "evaluation): single-run test MAPE (\\%) over the seeds (mean, standard deviation and range) and the MAPE "
           "of the seed ensemble. SRIC-GBR, one deterministic fit: " + f"{sric:.2f}" + "\\%.}",
           "\\label{tab:seeds_lf}", "\\small", "\\begin{tabular}{lccccc}", "\\toprule",
           "Model & Seeds & Mean & SD & Range & Seed ensemble \\\\", "\\midrule"] + lines + [
           "\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    open(os.path.join(OUT, name), "w").write("\n".join(tab) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposed", required=True, help="the final estimator (paper/transfer_dev.py), e.g. GBR:SRIC")
    ap.add_argument("--network", default="ICPINN-dh", help="the first-round network (dev-split forms in the dev table)")
    ap.add_argument("--gbr-input", default="SRICcv", help="input set of the first-round blend")
    ap.add_argument("--ablation", nargs="*", default=["GBR:SRICcv", "GBR:SRICnoref", "GBR:SRICq", "GBR:SRICnot",
                                                      "GBR:SRICstat", "GBR:F17", "ICPINN-d",
                                                      "ICReg-d",
                                                      "ICPINN-dh", "ICPINN-dh-clip", "ICReg-dh", "HYB:ICPINN-dh+SRICcv",
                                                      "HYB:ICPINN-dh-clip+SRICcv", "Ours-d", "PINN-d"])
    a = ap.parse_args()
    table_allrows()
    table_sensor()
    table_budget()
    first = f"HYB:{a.network}+{a.gbr_input}"
    numbers = {"dev": table_dev(["ICReg-d", "ICPINN-d", "ICReg-dh", "ICPINN-dh", "GBR:SRIC", "GBR:SRICcv"],
                                forms=(a.network, a.gbr_input)),
               "dev_transfer": table_transfer_dev(), "proposed": a.proposed, "first_round": first,
               "dev_transfer_asrun": table_transfer_dev("dev_transfer_asrun.tex", "_archived"),
               "ref_rule": table_ref_rule()}
    for prot, title in (("lf", "leakage-free evaluation"),
                        ("pp", "per-battery scaling of the PINN4SOH loader (used in our PI-MTL reproduction)")):
        src = Source(prot)
        main_models = ["GBR:kNN_t", "GBR:kNN_t_run"] + REPRO + ["GBR:F17", a.proposed]
        seeds = "3 in the CV and the pairs" if prot == "lf" else "3 in the CV, 10 in the pairs"
        numbers[prot] = dict(
            main=table_main(src, main_models, a.proposed, f"main_{prot}.tex",
                            (f"Test results on XJTU under the {title} (MAPE, \\%), retrospective: the XJTU test "
                             "results informed the input design and the selection criterion "
                             "(Section~\\ref{sec:protocol}). " if prot == "lf" else
                             f"Test results on XJTU under the {title}: MAPE (\\%) and RMSE (SOH percentage points). ")
                            + "Fixed split: all-dataset model; single-protocol: mean over the six protocol models; "
                            "CV: battery-level cross-validation, mean over the 55 cells; cross-protocol: "
                            + ("the 15 pairs (MAPE of each model: Table~\\ref{tab:transfer}, column All). "
                               if prot == "lf" else "mean over the 15 pairs. ")
                            + ("Filtered benchmark rows only; all finite records: Table~\\ref{tab:allrows}. "
                               if prot == "lf" else "")
                            + f"Networks: mean of the single runs over the seeds (10 in the fixed split, "
                            f"{seeds}), seed ensemble in parentheses. $\\Delta$: paired difference to PI-MTL "
                            "(negative: more accurate) per cell ($\\pm$ bootstrap SE) or per pair ($\\pm$ jackknife "
                            "SE), cells or pairs won in parentheses. 25-NN: mean label of the 25 training rows nearest "
                            "in $t$, from all training rows or, $^a$, from those of the test cell's protocol (in the "
                            "pairs: of the training protocol with its charge current, or all training rows if none "
                            "has it). " + ("Params: trainable parameters. " if prot == "pp" else "")
                            + "Lowest value per column in bold."
                            + (" $^\\dagger$Values published with PI-MTL (Tables 3, 1 and 2 of \\cite{zhu2026pimtl}: "
                               "all-dataset split, mean over the six single-protocol settings, mean over the 15 "
                               "cross-protocol pairs; their implementation and training setup, not run by us)."
                               if prot == "pp" else ""), f"tab:main_{prot}",
                            published=PUBLISHED_PIMTL if prot == "pp" else None,
                            breaks=("MLP", "GBR:F17", a.proposed), compact=prot == "lf"),
            protocols=table_protocols(src, REPRO + ["GBR:F17", a.network, a.proposed], a.proposed,
                                      f"protocols_{prot}.tex",
                                      f"Battery-level cross-validation on XJTU under the {title}: MAPE (\\%) per "
                                      "cycling protocol, mean over its cells (networks: mean over the seeds of the "
                                      "single-run MAPE; SRIC-PINN (reduced): seed ensemble).", f"tab:protocols_{prot}"),
            uq=table_uq(src, [a.network, "Ours", "PINN", "LSTM"], a.proposed, f"uq_{prot}.tex",
                        f"Uncertainty scores under the {title}: Spearman correlation with the absolute error of the "
                        "estimate (networks: seed ensemble; trees: their one fit) and relative risk at 80\\% coverage "
                        "(mean absolute error of the 80\\% least uncertain samples divided by that of all samples; 1 = "
                        "uninformative); computed per setting and averaged over the 12 CV folds and the 15 pairs. "
                        "$^a$Absolute difference between the trees' estimate and the seed-ensemble estimate of SRIC-PINN "
                        "(reduced), as a score for the trees' error (Section~\\SIref{si:uq}).", f"tab:uq_{prot}"))
        if prot == "pp":
            numbers[prot]["ablation"] = table_ablation(
                src, [a.proposed] + [m for m in a.ablation if m != a.proposed], a.proposed, f"ablation_{prot}.tex",
                f"Inputs and learners on XJTU under the {title}: battery-level CV MAPE (\\%, mean over the 55 cells) "
                "and cross-protocol MAPE (\\%). $\\Delta$: paired difference to the proposed estimator, variant minus "
                "proposed (positive: the variant is less accurate; per cell $\\pm$ bootstrap SE, or per pair $\\pm$ "
                "jackknife SE, as in Table~\\SIref{tab:main_pp}); won: cells (of 55) or pairs (of 15) in which the "
                "variant is more accurate than the proposed estimator. Networks: SRIC networks as seed ensembles, the "
                "reproduced networks with reference differences as single runs (mean over the seeds); + GBR: the "
                "average of the seed ensemble and the trees. Params as in Table~\\SIref{tab:main_pp}. Lowest MAPE per "
                "column in bold.", "tab:ablation_pp")
        else:
            numbers[prot]["inputs"] = table_inputs(src, ["GBR:F17", "GBR:SRICstat", "GBR:SRICq", "GBR:SRICnoref",
                                                         "GBR:SRICnot", a.proposed], a.proposed)
            numbers[prot]["learners"] = table_learners(
                src, ["ICReg-d", "ICPINN-d", "ICReg-dh", "ICPINN-dh", "ICPINN-dh-clip", first,
                      f"HYB:{a.network}-clip+{a.gbr_input}", "Ours-d", "PINN-d", "GBR:SRICcv", a.proposed], a.proposed)
            numbers[prot]["transfer_protocols"] = table_transfer_protocols(REPRO + ["GBR:F17", a.proposed], a.proposed)
        if prot == "lf":
            numbers[prot]["pairs"] = table_pairs(src, a.proposed)
            numbers[prot]["seeds"] = table_seeds(src)
            numbers[prot]["transfer"] = table_transfer_diag(
                ["GBR:kNN_t", "GBR:kNN_t_run", "MLP", "CNN", "LSTM", "Transformer", "PINN", "Ours", "GBR:F17",
                 a.network, f"{a.network}-clip", first,
                 f"HYB:{a.network}-clip+{a.gbr_input}", a.proposed], a.proposed)
        # robustness: rows whose charge reaches 3.80 V at least 120 s after the start of CC charging ('clean')
        numbers[prot]["clean"] = {m: dict(t3=src.t3(m, f"{ens_key(m)}_MAPE", rows="clean"),
                                          t1=src.t1(m, f"{ens_key(m)}_MAPE", rows="clean"),
                                          cv=src.cv_mape(m, ens_key(m), rows="clean"),
                                          cv_vs_Ours=paired_cv(src.cv_pb(m, ens_key(m), rows="clean"),
                                                               src.cv_pb("Ours", rows="clean"))
                                          if m != "Ours" else None)
                                  for m in [a.proposed, a.network, first, "Ours"] + REPRO[:-1]}
        # reference differences added to the inputs of PI-MTL and PINN4SOH, paired against the original models
        numbers[prot]["delta_inputs"] = {f"{m}-d vs {m}": dict(
            cv=src.cv_mape(f"{m}-d"), cv_ref=src.cv_mape(m), cv_vs=paired_cv(src.cv_pb(f"{m}-d"), src.cv_pb(m)),
            pair=src.pair_mape(f"{m}-d"), pair_ref=src.pair_mape(m), pair_vs=paired_pair(src.pair_pb(f"{m}-d"), src.pair_pb(m)))
            for m in ("Ours", "PINN")}
        # physics-informed head: SRIC-PINN against SRIC-Net on the full and on the reduced input
        numbers[prot]["head"] = {f"{a} vs {b}": dict(cv_vs=paired_cv(src.cv_pb(a), src.cv_pb(b)),
                                                     pair_vs=paired_pair(src.pair_pb(a), src.pair_pb(b)))
                                 for a, b in (("ICPINN-d", "ICReg-d"), ("ICPINN-dh", "ICReg-dh"))}
        # 10-seed / 3-seed ensembles
        numbers[prot]["ensemble"] = {m: dict(t3=src.t3(m, "ens_MAPE"), t1=src.t1(m, "ens_MAPE"),
                                             cv=src.cv_mape(m, "ens"), pair=src.pair_mape(m, "ens_MAPE"),
                                             cv_vs_Ours=paired_cv(src.cv_pb(m, "ens"), src.cv_pb("Ours", "ens"))
                                             if m != "Ours" else None)
                                     for m in [a.proposed, a.network, first, "Ours"] + REPRO[:-1]}
        # the proposed estimator against every baseline (not only PI-MTL), on all cells and on the 42 cells that are
        # never dev cells (batteries other than #3/#7/#13)
        nondev = lambda pb: None if pb is None else {n: v for n, v in pb.items() if int(n.split("-")[-1]) % 10 not in (3, 7)}
        numbers[prot]["vs_baselines"] = {m: dict(cv=paired_cv(src.cv_pb(a.proposed), src.cv_pb(m)),
                                                 cv_nondev=paired_cv(nondev(src.cv_pb(a.proposed)), nondev(src.cv_pb(m))),
                                                 pair=paired_pair(src.pair_pb(a.proposed), src.pair_pb(m)))
                                         for m in REPRO + ["GBR:F17", "GBR:kNN_t", "GBR:kNN_t_run"]}
        numbers[prot]["vs_ensembles"] = {m: dict(cv=paired_cv(src.cv_pb(a.proposed), src.cv_pb(m, "ens")),
                                                 pair=paired_pair(src.pair_pb(a.proposed), src.pair_pb(m, "ens")))
                                         for m in REPRO + ["ICPINN-dh", "ICReg-dh", "ICPINN-d", "ICReg-d"]}
        numbers[prot]["cv_foldmean"] = {m: src.cv_foldmean(m, ens_key(m)) for m in main_models + [a.network]}
        numbers[prot]["no_t_vs_Ours"] = dict(cv=paired_cv(src.cv_pb("GBR:SRICnot"), src.cv_pb("Ours")),
                                             pair=paired_pair(src.pair_pb("GBR:SRICnot"), src.pair_pb("Ours")))
    numbers["selection_weight"] = selection_weight(numbers["dev_transfer"])
    numbers["causal_train"] = causal_train()
    numbers["leak_common_rows"] = leak_common_rows()
    numbers["sensitivity"] = table_sensitivity()
    numbers["subwindow"] = table_subwindow()
    numbers["labels"] = table_labels()
    json.dump(numbers, open(os.path.join(HERE, "results", "paper_numbers.json"), "w"), indent=1, default=str)
    print("written", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
