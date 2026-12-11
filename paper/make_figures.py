#!/usr/bin/env python
"""Data figures of the paper (no trained model needed).

  fig_ic.pdf      Early and late IC peaks on XJTU (paper/peak_shift.py) and one cell's reference differences
  fig_leak.pdf    SOH vs the scaled cycle index under the paper's per-battery scaling and under leakage-free scaling
                  (every cell as a thin line, the median of each protocol thick, the 25-NN-on-t test MAPE in the panel)

  python paper/make_figures.py -> paper/figures/*.pdf
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "ic_study"))
from mtlsoh.data import BATCHES, _read_filtered, list_batteries  # noqa: E402
import icdata  # noqa: E402

OUT = os.path.join(HERE, "figures")
sys.path.insert(0, HERE)
from figstyle import CAT, COLOR, GRID, INK, INK2, LIGHT, W1, W2, shade, tint  # noqa: E402,F401  (sets the rcParams)
import figstyle  # noqa: E402

PROTO_LABEL = {"2C": "2C", "3C": "3C", "R2.5": "R2.5", "R3": "R3", "RW": "RW", "satellite": "Satellite"}


def save(fig, name):
    """vector PDF at the printed size (figstyle.save: bold tick labels and legends, TrueType fonts embedded)"""
    figstyle.save(fig, os.path.join(OUT, name + ".pdf"))


def battery(name):
    return next(b for b in list_batteries() if b["name"] == name)


def soh_rows(name, label_filter=True):
    df = _read_filtered(battery(name)["path"], label_filter=label_filter)
    return df["cycle index"].values.astype(int), df["capacity"].values / 2.0


def fig_ic(name="2C_battery-1", other="3C_battery-1"):
    import causal_ref
    import registry

    fig, axes = plt.subplots(2, 2, figsize=(W2, 4.45), constrained_layout=True)
    wide, peaks, present, change = axes.ravel()
    grid = np.linspace(3.60, 4.19, 33)
    centres = (grid[:-1] + grid[1:]) / 2
    with open(os.path.join(HERE, "results", "peak_shift.json")) as source:
        cells = list(json.load(source)["cells"].values())
    for index, (cell, current) in enumerate(((name, "4 A"), (other, "6 A"))):
        rows, _ = soh_rows(cell)
        curves = icdata._npz()[f"{cell}|w36"].astype(float)[rows]
        valid = curves[np.isfinite(curves).all(1), 32:]
        for stage, selected in (("early", valid[:10]), ("late", valid[-10:])):
            wide.plot(centres, selected.mean(0), color=CAT[index], label=f"{current}, {stage}",
                      ls="-" if stage == "early" else "--")
            values = np.sort([item[stage + "_V"] for item in cells if item["current"] == current])
            level = 3 - 2 * index - int(stage == "late")
            if level == 2:
                peaks.axvspan(values.min(), values.max(), color=tint(CAT[0], 0.1), lw=0)
            offset = ((np.arange(len(values)) * 3) % 7 - 3) * 0.075
            peaks.scatter(values, level + offset, s=9, marker="o" if stage == "early" else "s",
                          facecolor=tint(CAT[index], 0.55), edgecolor=shade(CAT[index]), linewidth=0.4)
            peaks.vlines(np.median(values), level - 0.33, level + 0.33, color=INK, lw=1.3, zorder=4)
    wide.set(title="(a) Two cells", xlabel="Voltage (V)", ylabel="dQ/dV (Ah/V)", xlim=(3.6, 4.2), ylim=(0, 7))
    wide.legend(loc="upper right", handlelength=1.7)
    peaks.set(title="(b) All 55 cells", xlabel="Peak voltage (V)", xlim=(3.765, 3.935), ylim=(-0.55, 3.55),
              xticks=[3.78, 3.83, 3.88, 3.93], yticks=[3, 2, 1, 0],
              yticklabels=["4 A early", "4 A late", "6 A early", "6 A late"])
    peaks.tick_params(axis="y", length=0)
    peaks.spines["left"].set_visible(False)
    rows, _ = soh_rows(name)
    grid = np.linspace(3.80, 4.20, 33)
    centres = (grid[:-1] + grid[1:]) / 2
    rec, f16raw, cur_ff, first_curve = registry._record(name, "w38")
    stages = np.linspace(0, len(rows) - 1, 3).astype(int)
    refs = causal_ref.reference_rows("online", (name, "w38"), rec, f16raw, rows[stages])
    for row, color, style in zip(rows[stages], (CAT[0], INK2, CAT[5]), ("--", "-.", "-")):
        eligible = refs[int(row)]
        reference = cur_ff[eligible[eligible >= first_curve], 32:].mean(0)
        curve = cur_ff[row, 32:]
        present.plot(centres, curve, color=color, ls=style, label=f"Record {row + 1}")
        change.plot(centres, curve - reference, color=color, ls=style)
    present.set(title="(c) One cell at 4 A", xlabel="Voltage (V)", ylabel="dQ/dV (Ah/V)")
    present.legend(loc="upper right", handlelength=1.9)
    change.set(title="(d) Change from reference", xlabel="Voltage (V)", ylabel=r"$\Delta$ dQ/dV (Ah/V)")
    change.axhline(0, color=INK2, lw=0.65, zorder=1)
    for axis in axes.ravel():
        axis.grid(True, axis="x" if axis is peaks else "both")
    save(fig, "fig_ic")


def running_median(y, w=9):
    """centred running median over w consecutive kept cycles (shorter windows at the ends); for display only"""
    h = w // 2
    return np.array([np.median(y[max(0, i - h): i + h + 1]) for i in range(len(y))])


LABEL_OFFSET = {"3C": (-0.06, -0.022), "RW": (0.03, -0.01), "2C": (0.03, 0.0), "R2.5": (0.03, 0.0), "R3": (0.03, 0.006),
                "satellite": (0.03, 0.0)}


def fig_leak():
    """SOH against the scaled cycle index t: (a) per-battery scaling of the PINN4SOH loader (our PI-MTL reproduction); (b) leakage-free scaling
    of the all-dataset benchmark (rows of the features-only three-sigma filter, t = 2k/K_max - 1 with K_max the
    longest training life). Thin lines: the 55 cells (running median over 9 cycles); thick lines: median of each
    protocol's cells, drawn where all of them are still in test; text: test MAPE of the 25-NN regressor on t alone
    (experiments/reference_t_only.py -> results/reference_t_only.json)."""
    bats = list_batteries()
    free = {b["name"]: _read_filtered(b["path"], label_filter=False) for b in bats}
    kmax = max(float(free[b["name"]]["cycle index"].max()) for b in bats if not b["is_test"])
    cells = ([], [])
    for b in bats:
        rows, soh = soh_rows(b["name"])
        cells[0].append((b["batch"], 2 * (rows - rows.min()) / (rows.max() - rows.min()) - 1, running_median(soh)))
        d = free[b["name"]]
        cells[1].append((b["batch"], 2 * d["cycle index"].values / kmax - 1, running_median(d["capacity"].values / 2.0)))
    ref = json.load(open(os.path.join(ROOT, "results", "reference_t_only.json")))
    grid = np.linspace(-1, 1, 401)
    halo = [pe.withStroke(linewidth=3.0, foreground="white")]
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.9), constrained_layout=True, sharey=True)
    for a, cs_all, norm in zip(ax, cells, ("min-max", "train-stats")):
        for j, batch in enumerate(BATCHES):
            cs = [(t, s) for bb, t, s in cs_all if bb == batch]
            Y = np.full((len(cs), len(grid)), np.nan)
            for r, (t, s) in enumerate(cs):
                a.plot(t, s, color=tint(CAT[j], 0.45), lw=0.5, zorder=1)
                m = (grid >= t[0]) & (grid <= t[-1])
                Y[r, m] = np.interp(grid[m], t, s)
            med = np.median(Y, 0)
            a.plot(grid, med, color=CAT[j], lw=1.6, zorder=3, path_effects=halo,   # NaN once a cell ends
                   label=PROTO_LABEL[batch])
            if norm == "train-stats":       # direct labels at the end of the median curves (readable in greyscale)
                e = int(np.where(np.isfinite(med))[0][-1])
                dx, dy = LABEL_OFFSET.get(batch, (0.03, 0.0))
                a.text(grid[e] + dx, med[e] + dy, PROTO_LABEL[batch], color=shade(CAT[j]), fontsize=8,
                       fontweight="bold", ha="left", va="center", zorder=4, path_effects=halo)
        a.text(0.97, 0.96, f"25-NN on t alone\ntest MAPE {100 * ref[norm]['all']['kNN25']['MAPE']:.2f}%",
               transform=a.transAxes, ha="right", va="top", fontsize=8, color=INK, linespacing=1.25)
        a.grid(True, axis="both")
    ax[0].set(xlabel="Scaled cycle index t (per-battery min–max)", ylabel="SOH",
              title="(a) Per-battery scaling")
    ax[1].set(xlabel="Scaled cycle index t (training range)", title="(b) Leakage-free scaling")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=len(BATCHES), handlelength=1.8)
    save(fig, "fig_leak")


def fig_pipeline():
    """schematic of the proposed estimator: self-referenced IC features -> gradient-boosted trees"""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    H = 3.25                                      # lettering 8-8.5 pt at the final width (journal: 8-12 pt)
    fig = plt.figure(figsize=(W2, H))
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0, 100); ax.set_ylim(0, 41); ax.axis("off")
    # semantic colours: features (teal), the self-reference and the proposed estimator (vermilion, the colour of
    # SRIC-GBR in the result figures)
    FEAT, OWN = "#1F6F8B", COLOR["SRIC-GBR"]

    def box(x, y, w, h, head, body="", col=FEAT, fill=0.10, size=8.5, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=tint(col, fill),
                                    ec=shade(col), lw=0.9, ls=ls))
        # heading (bold) and body (regular) centred together in the box; sizes converted from points to data units
        u = 41 / (H * 72 * 0.98)
        n = body.count("\n") + 1 if body else 0
        head_h, body_h, gap = 1.25 * size * u, n * 1.3 * (size - 0.5) * u, 0.7
        top = y + h / 2 + (head_h + (gap + body_h if body else 0)) / 2
        ax.text(x + w / 2, top - head_h / 2, head, ha="center", va="center", fontsize=size, color=INK,
                fontweight="bold")
        if body:
            ax.text(x + w / 2, top - head_h - gap, body, ha="center", va="top", fontsize=size - 0.5, color=INK,
                    linespacing=1.3)

    def arrow(x0, y0, x1, y1, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7.5, lw=0.9, color=INK2,
                                     shrinkA=0, shrinkB=0, ls=ls))

    # four columns at the text width: measured features, the causal self-reference, the input, the estimators
    box(0.5, 29, 27, 11, "IC curve $\\mathbf{C}_k$", "$Q$ and d$Q$/d$V$ on 32 bins\nof the CC charge, 3.8–4.2 V")
    box(0.5, 14, 27, 11, "Charge statistics $\\mathbf{f}_k$", "16 of the CC and\nconstant-voltage phases")
    box(0.5, 1, 27, 9, "Cycle index $t_k$", "scaled with the training range")
    box(30.5, 17.5, 28, 18, "Self-reference",
        "$\\Delta\\mathbf{C}_k=(\\mathbf{C}_k-\\bar{\\mathbf{C}}_k)/\\boldsymbol{\\sigma}_C$\n"
        "$\\Delta\\mathbf{f}_k=(\\mathbf{f}_k-\\bar{\\mathbf{f}}_k)/\\boldsymbol{\\sigma}_f$\n\n"
        "$\\bar{\\mathbf{C}}_k,\\bar{\\mathbf{f}}_k$: mean of the first ten\ncycles kept by a running\n"
        "three-sigma filter over the\ncycles recorded up to $k$", col=OWN)
    box(61.5, 6, 13.5, 34, "SRIC input", "$\\mathbf{C}_k,\\ \\Delta\\mathbf{C}_k$\n$\\mathbf{f}_k,\\ \\Delta\\mathbf{f}_k$\n$t_k$"
        "\n\n161\nnumbers", col=OWN)
    box(78, 16, 21.5, 14, "SRIC-GBR", "boosted trees,\n500 iterations,\nrate 0.05 → $\\hat{S}_k$", col=OWN, fill=0.16)
    arrow(27.8, 38.3, 61.2, 38.3); arrow(27.8, 31.5, 30.2, 31.5)
    arrow(27.8, 21.0, 30.2, 21.0); arrow(27.8, 15.5, 61.2, 15.5); arrow(27.8, 5.5, 61.2, 8.5)
    arrow(58.8, 26.5, 61.2, 26.5)
    arrow(75.3, 23, 77.7, 23)
    save(fig, "fig_method")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if "--method-only" in sys.argv:
        fig_pipeline()
        sys.exit()
    fig_ic()
    fig_leak()
    fig_pipeline()
    print("written", sorted(f for f in os.listdir(OUT) if f.endswith(".pdf")))
