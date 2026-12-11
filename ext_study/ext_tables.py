#!/usr/bin/env python
"""LaTeX tables of the external validation on TJU from ext_study/results/ext_summary.json (ext_summary.py).

  python ext_study/ext_tables.py -> paper/tables/tju_lf.tex, tju_ablation_lf.tex, tju_settings_lf.tex,
      tju_protocol_lf.tex

Leakage-free protocol: fixed-split MAPE per batch, battery-level CV MAPE per batch and pooled with the paired per-cell
difference to PI-MTL, transfer MAPE (leave one condition out) per batch and pooled with the paired per-setting
difference to PI-MTL; models as columns.
CV MAPE per batch and pooled as the mean over the cells, also over the 26 fixed-split test cells (outside the
networks' learning-rate selection); networks with their seed ensemble in parentheses; the condition-aware 25-NN on
the cycle index as a control column; the transfer of the networks at the XJTU learning rate (factor 1, ext_nets.py
--phase frozen) and the paired difference to PI-MTL at that rate; bootstrap strata (batch, condition); the
window-charge variant of the trees (GBR:SRICq) in the ablation.
The article's table (tju_lf) leads each block with the comparisons least affected by the reuse of TJU cells (CV of the
26 fixed-split test cells; transfer with the networks at their XJTU learning rate), marks the poolings added after the
first results and the revised reference of the test cells, and compares SRIC-GBR with the networks; the trees on the
17 inputs are in Table tab:inputs (pooled), the trees on parts of the SRIC input in Online Resource 1 (tju_ablation_lf,
also paired against SRIC-GBR).
tju_protocol_lf (Online Resource 1): SRIC-GBR under the original protocol of the validation, committed before its
first test evaluation (the earlier, whole-record reference of the test cells; results/ext_summary_archived.json,
ext_summary.py --tag archived), and as reported.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "paper", "tables")
BATCHES = ["TJU-NCA", "TJU-NCM", "TJU-NCMNCA"]
POOL = "TJU (pooled)"
MODELS = [("GBR:kNN_t_run", "25-NN on $t$$^a$"), ("PINN", "PINN4SOH"), ("Ours", "PI-MTL"),
          ("Transformer", "Transformer"), ("GBR:F17", "16 stat.\\ + $t$"),
          ("GBR:SRICstat", "16 stat.\\ + $\\Delta$"), ("GBR:SRICq", "charge + 16 stat.\\ + $\\Delta$"),
          ("GBR:SRICnoref", "curve + 16 stat."), ("GBR:SRICnot", "SRIC without $t$"), ("GBR:SRIC", "SRIC-GBR")]
NAME = dict(MODELS)
NETS = ("PINN", "Ours", "Transformer")
# (columns, header groups (title, width), paired differences (key in ext_summary, reference label, reference model))
LAYOUT = {
    "main": (["GBR:kNN_t_run", "PINN", "Ours", "Transformer", "GBR:SRIC"],
             [("Control", 1), ("Networks", 3), ("Proposed", 1)],
             [("vs_ref", "PI-MTL", "Ours")]),
    "ablation": (["GBR:F17", "GBR:SRICstat", "GBR:SRICq", "GBR:SRICnoref", "GBR:SRICnot", "GBR:SRIC"],
                 [("Gradient-boosted trees on", 5), ("Proposed", 1)],
                 [("vs_ref", "PI-MTL", "Ours"), ("vs_sric", "SRIC-GBR", "GBR:SRIC")]),
}
BATCH_NAME = {"TJU-NCA": "NCA", "TJU-NCM": "NCM", "TJU-NCMNCA": "NCM+NCA", POOL: "All"}

CAPTION = {
    "lf": "External validation on the TJU dataset (leakage-free evaluation, MAPE in \\% on the filtered rows; all finite "
          "records: Online Resource~1, Section~\\SIref{si:allrows}), each batch fitted "
          "separately. First in each block: the fixed-split test cells and the CV of these 26 cells, excluded from the "
          "TJU learning-rate selection, and the transfer with the networks at their XJTU learning rate (Online "
          "Resource~1, Section~\\SIref{si:tju_protocol}). Fixed split: the test cells of PINN4SOH per batch (13, "
          "11 and 2); CV: four folds per batch, mean over the cells; transfer: one condition left out, mean over "
          "the settings. Networks: mean of the single runs over the seeds, seed ensemble in parentheses, at the "
          "learning rate re-selected per batch unless stated. Reference of the test cells: the causal rule, adopted after the first results "
          "(original protocol: Online Resource~1, Table~\\SIref{tab:tju_protocol_lf}). $^a$25-NN on $t$ from the "
          "training cells of the test cell's condition (transfer: of its charge rate, or all training cells if "
          "none has it). $^b$Pooled over the batches, added after the first results. $\\Delta$: model minus "
          "PI-MTL per cell ($\\pm$ bootstrap SE, stratified by batch and condition and, for the 26 cells, conditional on the observed "
          "strata) or per setting ($\\pm$ SD$/\\sqrt{11}$), cells or settings won "
          "in parentheses (of the 26 or 130 cells or the 11 settings). Trees on other inputs: Table~\\ref{tab:inputs}. Lowest value per row in bold.",
    "ablation": "Inputs of the trees on the TJU dataset per batch (leakage-free evaluation, MAPE in \\%; settings, "
                "means and paired differences as in Table~\\ref{tab:tju_lf} of the article, except that in the transfer "
                "settings the comparator is PI-MTL with its learning rate re-selected on TJU (retuned), not at its XJTU "
                "learning rate; pooled values also in Table~\\ref{tab:inputs}): gradient-boosted trees, unchanged from XJTU, on the 16 statistics and $t$, "
                "on the 16 statistics with their reference differences ($\\Delta$), on these with the window charge "
                "$Q(4.20\\,\\mathrm{V})-Q(3.80\\,\\mathrm{V})$ and its reference difference in place of the IC curve "
                "(charge), on the IC curve and the 16 statistics without reference differences, on the SRIC input "
                "without the cycle index $t$, and on the full SRIC input (SRIC-GBR). $\\Delta$ vs SRIC-GBR: variant "
                "minus SRIC-GBR, with the cells or settings in which the variant is more accurate in parentheses. "
                "Lowest value per row in bold.",
}


def f2(x):
    return "--" if x is None else f"{x:.2f}"


def table(prot, res, layout="main", caption=None, label=None):
    r = res[prot]
    keys, groups, deltas = LAYOUT[layout]
    ncol = 1 + len(keys)

    def mape_row(label, get):
        """networks: single-run mean with the seed ensemble ('MODEL+ens') in parentheses; best value bold"""
        vals = [get(m) for m in keys]
        ens = [get(f"{m}+ens") if m in NETS else None for m in keys]
        ok = [v for v in vals + ens if v is not None]
        best = round(min(ok), 2) if ok else None
        b = lambda v: f"\\textbf{{{f2(v)}}}" if v is not None and round(v, 2) == best else f2(v)  # noqa: E731
        cells = [b(v) + (f" ({b(e)})" if e is not None else "") for v, e in zip(vals, ens)]
        return "\\quad " + label + " & " + " & ".join(cells) + " \\\\"

    def delta_row(label, block, dkey, ref, frozen=False):
        cells = []
        for m in keys:
            if m == ref:
                cells.append("reference")
                continue
            mm = f"{m}@f1" if frozen and m in ("Ours", "PINN") else m
            v = block.get(mm, {}).get(dkey)
            pm = "{\\pm}" if layout == "main" else "\\pm"   # article's table: no spacing around +- (width)
            cells.append("--" if not v else f"${v['mean']:+.2f}{pm}{v['se']:.2f}$ ({v['won']})")
        return "\\quad " + label + " & " + " & ".join(cells) + " \\\\"

    head, rules, c = [], [], 2
    for title, width in groups:
        head.append(f"\\multicolumn{{{width}}}{{c}}{{{title}}}" if width > 1 else title)
        rules.append(f"\\cmidrule(lr){{{c}-{c + width - 1}}}")
        c += width
    lines = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption or CAPTION[prot]}}}",
             f"\\label{{{label or f'tab:tju_{prot}'}}}",
             *(["\\footnotesize", "\\setlength{\\tabcolsep}{3pt}"] if layout == "main" else ["\\small"]),
             "\\begin{adjustbox}{max width=\\textwidth}",
             "\\begin{tabular}{l" + "c" * len(keys) + "}", "\\toprule", " & " + " & ".join(head) + " \\\\",
             "".join(rules), "Setting & " + " & ".join(NAME[m] for m in keys) + " \\\\", "\\midrule",
             f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Fixed split}}}} \\\\"]
    for g in BATCHES:
        lines.append(mape_row(BATCH_NAME[g], lambda m, g=g: (r[g]["fixed"] or {}).get(m, {}).get("mape")))
    lines += ["\\addlinespace", f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Battery-level CV}}}} \\\\"]
    if layout == "main":
        tc = r[POOL]["cv_fixed_test_cells"]
        n_tc = tc["GBR:SRIC"]["n"]
        lines.append(mape_row(f"{n_tc} test cells$^b$", lambda m: tc.get(m, {}).get("cell_mape")))
        lines.append(delta_row("$\\Delta$ vs PI-MTL", tc, "vs_ref", "Ours"))
        lines.append(mape_row("All 130 cells$^b$", lambda m: r[POOL]["cv"].get(m, {}).get("cell_mape")))
        lines.append(delta_row("$\\Delta$ vs PI-MTL", r[POOL]["cv"], "vs_ref", "Ours"))
        for g in BATCHES:
            lines.append(mape_row(BATCH_NAME[g], lambda m, g=g: r[g]["cv"].get(m, {}).get("cell_mape")))

        def frozen(g):
            def get(m):
                if m.split("+")[0] in ("Ours", "PINN"):
                    mm = m.replace("+ens", "@f1+ens") if m.endswith("+ens") else f"{m}@f1"
                    return (r[g]["transfer"].get(mm) or {}).get("mape")
                return r[g]["transfer"].get(m, {}).get("mape")
            return get
        lines += ["\\addlinespace", f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Transfer (one condition left out), "
                  "networks at their XJTU learning rate, without TJU retuning}} \\\\"]
        lines.append(mape_row("All 11 settings", frozen(POOL)))
        lines.append(delta_row("$\\Delta$ vs PI-MTL", r[POOL]["transfer"], "vs_frozen", "Ours", frozen=True))
        for g in BATCHES:
            lines.append(mape_row(BATCH_NAME[g], frozen(g)))
        lines += ["\\addlinespace", f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Transfer, networks at the re-selected "
                  "learning rate}} \\\\"]
        lines.append(mape_row("All 11 settings", lambda m: r[POOL]["transfer"].get(m, {}).get("mape")))
        lines.append(delta_row("$\\Delta$ vs PI-MTL", r[POOL]["transfer"], "vs_ref", "Ours"))
    else:
        for g in BATCHES + [POOL]:
            lines.append(mape_row(BATCH_NAME[g], lambda m, g=g: r[g]["cv"].get(m, {}).get("cell_mape")))
        for dkey, ref_name, ref in deltas:
            lines.append(delta_row(f"$\\Delta$ vs {ref_name} (of 130)", r[POOL]["cv"], dkey, ref))
        lines += ["\\addlinespace",
                  f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Transfer (leave one condition out)}}}} \\\\"]
        for g in BATCHES + [POOL]:
            lines.append(mape_row(BATCH_NAME[g], lambda m, g=g: r[g]["transfer"].get(m, {}).get("mape")))
        for dkey, ref_name, ref in deltas:
            retuned = " retuned" if ref == "Ours" else ""      # the networks' re-selected learning rate (caption)
            lines.append(delta_row(f"$\\Delta$ vs {ref_name}{retuned} (of 11)", r[POOL]["transfer"], dkey, ref))
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table*}", ""]
    return "\n".join(lines)


def table_settings(res, prot="lf"):
    """transfer MAPE per held-out condition: PI-MTL at the XJTU learning rate and
    retuned, the trees on the 17 statistics, SRIC-GBR and its paired difference to PI-MTL at the XJTU rate, and the
    trees with the window charge or without reference differences"""
    tr = res[prot][POOL]["transfer"]
    cols = ["Ours@f1", "Ours", "GBR:F17", "GBR:SRIC", "GBR:SRICq", "GBR:SRICnoref"]
    settings = list(tr["GBR:SRIC"]["per_setting"])

    def label(st):
        _, batch, cond = st.split(":")
        temp, rest = cond[2:].split("-", 1)
        ch, dis = rest.split("_")
        ch = {"025": "0.25", "05": "0.5", "1": "1"}[ch]
        b = BATCH_NAME[batch]
        return f"{b}, {temp}\\,$^\\circ$C, {ch}C" + (f"/{dis}C" if batch == "TJU-NCMNCA" else "")

    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Transfer to a held-out operating condition on the TJU dataset (leakage-free evaluation, MAPE in "
             "\\%): trained on the other conditions of the batch, tested on all cells of the held-out condition "
             "(temperature, charge rate and, for the NCM+NCA cells, discharge rate). PI-MTL: mean over 3 seeds, at the "
             "learning rate selected on XJTU (XJTU rate) and re-selected on the batch's dev cells (retuned). "
             "$\\Delta$: SRIC-GBR minus PI-MTL at the XJTU rate. Charge and no $\\Delta$: the tree variants of "
             "Table~\\ref{tab:pairs_lf}. Lowest value per row in bold.}",
             "\\label{tab:tju_settings_lf}", "\\small", "\\begin{tabular}{lccccccc}", "\\toprule",
             " & \\multicolumn{2}{c}{PI-MTL} & Trees on & & & \\multicolumn{2}{c}{SRIC-GBR variants} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){7-8}",
             "Held-out condition & XJTU rate & retuned & 16 stat.\\ + $t$ & SRIC-GBR & $\\Delta$ & charge & "
             "no $\\Delta$ \\\\", "\\midrule"]
    for st in settings:
        v = [tr[m]["per_setting"][st] for m in cols]
        b = min(v)
        cell = [("\\textbf{%.2f}" % x) if round(x, 2) == round(b, 2) else "%.2f" % x for x in v]
        d = v[3] - v[0]
        lines.append(f"{label(st)} & {cell[0]} & {cell[1]} & {cell[2]} & {cell[3]} & ${d:+.2f}$ & {cell[4]} & "
                     f"{cell[5]} \\\\")
    mean = [sum(tr[m]["per_setting"][st] for st in settings) / len(settings) for m in cols]
    lines += ["\\midrule", "Mean & " + " & ".join("%.2f" % x for x in mean[:4]) + f" & ${mean[3] - mean[0]:+.2f}$ & "
              + " & ".join("%.2f" % x for x in mean[4:]) + " \\\\", "\\bottomrule", "\\end{tabular}",
              "\\end{table}"]
    return "\n".join(lines).replace("\\begin{table}[t]", "\\begin{table*}[t]").replace(
        "\\end{table}", "\\end{table*}").replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\n"
                                                  "\\begin{tabular}", 1).replace(
        "\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}", 1) + "\n"


def table_protocol(res, arch, prot="lf"):
    """SRIC-GBR on TJU under the original protocol, committed before the first test evaluation (the earlier,
    whole-record reference of the test cells; ext_summary.py --tag archived), and as reported (causal reference);
    PI-MTL is the same in both (no reference)."""
    def row(name, r, m):
        fx = [r[prot][g]["fixed"][m]["mape"] for g in BATCHES]
        cvb = [r[prot][g]["cv"][m]["cell_mape"] for g in BATCHES]
        cv, tr = r[prot][POOL]["cv"][m], r[prot][POOL]["transfer"][m]
        head = f"{name} & " + " & ".join("%.2f" % x for x in fx + cvb) + f" & {cv['cell_mape']:.2f} & "
        if m == "Ours":
            return (head + f"reference & {tr['mape']:.2f} & reference & "
                    f"reference ({r[prot][POOL]['transfer']['Ours@f1']['mape']:.2f}) \\\\")
        d, t, f = cv["vs_ref"], tr["vs_ref"], tr["vs_frozen"]
        return (head + f"${d['mean']:+.2f}\\pm{d['se']:.2f}$ ({d['won']}) & {tr['mape']:.2f} & "
                f"${t['mean']:+.2f}\\pm{t['se']:.2f}$ ({t['won']}) & ${f['mean']:+.2f}\\pm{f['se']:.2f}$ ({f['won']}) \\\\")
    lines = ["\\begin{table*}[t]", "\\centering",
             "\\caption{SRIC-GBR on the TJU cells under the original protocol of the external validation, committed "
             "before its first test evaluation, and as reported in the article (MAPE in \\%; both rows use the scaling "
             "with the statistics of the training cells). $^a$Original protocol, whole-record test reference: "
             "the reference of a test row is the mean of the cell's rows kept by the three-sigma filter over its "
             "whole record up to that row until ten have accumulated, and of the first ten thereafter; the "
             "look-ahead lies in the filter, which uses the later records. $^b$Causal test reference of Section~\\ref{sec:sric}, selected on the XJTU dev cells. "
             "Networks and training cells "
             "are the same in both. Fixed split and CV per batch (CV: mean over the batch's cells); All: mean over the "
             "130 cells, $\\Delta$ per cell (cells won of 130); transfer: mean over the 11 held-out conditions, "
             "$\\Delta$ to PI-MTL with its re-selected learning rate and at its XJTU learning rate (its MAPE there in "
             "parentheses; settings won of 11); settings and SEs as in Table~\\ref{tab:tju_lf} of the article.}",
             "\\label{tab:tju_protocol_lf}", "\\small", "\\begin{adjustbox}{max width=\\textwidth}",
             "\\begin{tabular}{lccccccccccc}", "\\toprule",
             " & \\multicolumn{3}{c}{Fixed split} & \\multicolumn{5}{c}{Battery-level CV} & "
             "\\multicolumn{3}{c}{Transfer} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-9}\\cmidrule(lr){10-12}",
             " & NCA & NCM & NCM+NCA & NCA & NCM & NCM+NCA & All & $\\Delta$ vs PI-MTL & MAPE & $\\Delta$, re-selected & "
             "$\\Delta$, XJTU rate \\\\", "\\midrule",
             row("PI-MTL", res, "Ours"),
             row("SRIC-GBR, original$^a$", arch, "GBR:SRIC"),
             row("SRIC-GBR, as reported$^b$", res, "GBR:SRIC"),
             "\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def cv_conditions(res, prot="lf"):
    """battery-level CV MAPE per TJU condition (mean over the condition's cells; Fig. tju_cv_lf) and the number of
    conditions in which SRIC-GBR is more accurate than PI-MTL -> ext_study/results/tju_conditions.json"""
    import sys
    sys.path.insert(0, HERE)
    import ext_data as D
    out, won, won_tf = {}, 0, 0
    for g in BATCHES:
        cells = res[prot][g]["cv_cells"]
        for c in D.conditions(g):
            ns = [n for n in cells["GBR:SRIC"] if D.BATS[n]["cond"] == c]
            v = {m: sum(cells[m][n] for n in ns) / len(ns) for m in ("GBR:SRIC", "Ours", "PINN", "Transformer",
                                                                     "GBR:F17")}
            v["n"], v["cells_won_vs_Ours"] = len(ns), sum(cells["GBR:SRIC"][n] < cells["Ours"][n] for n in ns)
            out[f"{g}|{c}"] = v
            won += v["GBR:SRIC"] < v["Ours"]
            won_tf += v["GBR:SRIC"] < v["Transformer"]
    out = dict(conditions=out, won_vs_Ours=won, won_vs_Transformer=won_tf, n_conditions=len(out))
    json.dump(out, open(os.path.join(HERE, "results", "tju_conditions.json"), "w"), indent=1)
    return out


def main():
    res = json.load(open(os.path.join(HERE, "results", "ext_summary.json")))
    cv_conditions(res)
    for name, args in (("tju_lf.tex", ("lf", res, "main")),
                       ("tju_ablation_lf.tex", ("lf", res, "ablation", CAPTION["ablation"], "tab:tju_ablation_lf"))):
        with open(os.path.join(OUT, name), "w") as fh:
            fh.write(table(*args))
        print("wrote", os.path.join(OUT, name))
    with open(os.path.join(OUT, "tju_settings_lf.tex"), "w") as fh:
        fh.write(table_settings(res))
    print("wrote", os.path.join(OUT, "tju_settings_lf.tex"))
    arch = json.load(open(os.path.join(HERE, "results", "ext_summary_archived.json")))
    with open(os.path.join(OUT, "tju_protocol_lf.tex"), "w") as fh:
        fh.write(table_protocol(res, arch))
    print("wrote", os.path.join(OUT, "tju_protocol_lf.tex"))


if __name__ == "__main__":
    main()
