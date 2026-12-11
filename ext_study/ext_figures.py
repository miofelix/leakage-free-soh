#!/usr/bin/env python
"""Figures of the external validation: battery-level CV MAPE per TJU condition (from ext_study/results/ext_summary.json)
and IC curves of one cell per TJU batch (fig_tju_ic).

Bars: mean per-cell CV MAPE of the cells of a condition (networks: per-cell MAPE averaged over the 3 seeds); error
bars: standard error over the condition's cells; n: cells of the condition.

  python ext_study/ext_figures.py [--prot lf [pp]] -> paper/figures/fig_tju_cv_<prot>.{pdf,png} (the paper uses lf)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtrans  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "paper"))
import ext_data as D  # noqa: E402
from make_figures import OUT, W2, save  # noqa: E402
from figstyle import COLOR, GRID, INK, INK2, bar_kw  # noqa: E402  (sets the rcParams)

MODELS = [("GBR:SRIC", "SRIC-GBR"), ("Ours", "PI-MTL"), ("PINN", "PINN4SOH"), ("Transformer", "Transformer"),
          ("GBR:F17", "GBR (16 statistics + $t$)")]
BATCHES = [("TJU-NCA", "NCA"), ("TJU-NCM", "NCM"), ("TJU-NCMNCA", "NCM+NCA, discharge rate")]
RATE = {"025": "0.25C", "05": "0.5C", "1": "1C"}


def cond_label(group: str, cond: str) -> str:
    """CY<temperature>-<charge rate>_<discharge rate> -> tick label, with the number of cells of the condition"""
    temp, rest = cond[2:].split("-")
    charge, dis = rest.split("_")
    n = sum(1 for b in D.BATS.values() if b["group"] == group and b["cond"] == cond)
    if group == "TJU-NCMNCA":
        return f"{dis}C\n\nn = {n}"
    return f"{temp} °C\n{RATE[charge]}\nn = {n}"


def fig_cv(prot: str, res: dict):
    fig, ax = plt.subplots(figsize=(W2, 2.8), constrained_layout=True)
    x, labels, groups, pos = [], [], [], 0.0
    for g, name in BATCHES:
        xs = []
        for c in D.conditions(g):
            x.append(pos), labels.append(cond_label(g, c)), xs.append(pos)
            pos += 1.0
        groups.append((xs[0] - 0.5, xs[-1] + 0.5, name))
        pos += 0.5
    x = np.array(x)
    w = 0.8 / len(MODELS)
    for j, (m, lab) in enumerate(MODELS):
        mu, se = [], []
        for g, _ in BATCHES:
            cells = res[prot][g]["cv_cells"].get(m)
            for c in D.conditions(g):
                v = [cells[n] for n in cells if D.BATS[n]["cond"] == c] if cells else []
                mu.append(np.mean(v) if v else np.nan)
                se.append(np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan)
        kw = bar_kw(COLOR.get(lab, INK2))
        kw["error_kw"].update(capsize=1.5)
        ax.bar(x + (j - (len(MODELS) - 1) / 2) * w, mu, w * 0.86, yerr=se, label=lab, zorder=2, **kw)
    ax.set_xticks(x, labels)
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    ax.set_ylabel("CV test MAPE (%)")
    ax.grid(True, axis="y")
    top = ax.get_ylim()[1] * 1.18
    ax.set_ylim(0, top)
    tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
    for i, (a, b, name) in enumerate(groups):
        ax.text((a + b) / 2, 0.97, name, transform=tr, ha="center", va="top", color=INK, fontweight="bold")
        if i:
            ax.axvline(a - 0.25, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=min(len(MODELS), 5), handlelength=1.4)
    save(fig, f"fig_tju_cv_{prot}")


def fig_tju_ic(cells=("TJU-NCA/CY25-05_1-#1", "TJU-NCM/CY25-05_1-#1", "TJU-NCMNCA/CY25-05_1-#1")):
    """dQ/dV on the 3.80-4.20 V window of one cell per TJU batch (25 degC, 0.5C charge) at six stages of its record
    (raw curves of ext_study/ext_raw.py; the procedure of the XJTU curves)"""
    import pandas as pd
    grid = np.linspace(3.80, 4.20, 33)
    mid = (grid[:-1] + grid[1:]) / 2
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.7), constrained_layout=True, sharey=True)
    for ax, name, title in zip(axs, cells, ("(a) NCA", "(b) NCM", "(c) NCM+NCA")):
        cur = D.raw_curves(name)
        soh = pd.read_csv(D.BATS[name]["path"])["capacity"].values / D.BATS[name]["nominal"]
        n = min(len(cur), len(soh))
        stages = np.linspace(0, n - 1, 6).astype(int)
        ramp = plt.cm.viridis(np.linspace(0.82, 0.0, len(stages)))
        for j, i in enumerate(stages):
            ax.plot(mid, cur[i, 32:], color=ramp[j], label=f"{soh[i]:.2f}")
        ax.set(xlabel="Voltage (V)", title=f"{title}, battery {name.rsplit('#', 1)[-1]}", ylim=(1.3, 5.6))
        ax.legend(loc="upper center", ncol=3, handlelength=1.0, columnspacing=0.8, fontsize=6.5, title="SOH",
                  title_fontsize=6.5)
        ax.grid(True, axis="both")
    axs[0].set_ylabel("dQ/dV (Ah/V)")
    save(fig, "fig_tju_ic")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prot", nargs="+", default=["lf"])
    a = ap.parse_args()
    res = json.load(open(os.path.join(HERE, "results", "ext_summary.json")))
    fig_tju_ic()
    for prot in a.prot:
        fig_cv(prot, res)
        print("written", os.path.join(OUT, f"fig_tju_cv_{prot}.pdf"))


if __name__ == "__main__":
    main()
