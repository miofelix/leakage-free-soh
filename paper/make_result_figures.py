#!/usr/bin/env python
"""Result figures of the paper (need the test runs and paper/make_tables.py's inputs).

  fig_contrasts.pdf    transfer error reductions from the two input comparisons on all finite records
  fig_cv_<prot>.pdf    battery-level CV: MAPE per protocol (mean over the protocol's cells +- its standard error)
  fig_traj_<prot>.pdf  one test cell per protocol: measured SOH with the estimates of the proposed model and of PI-MTL
                       (10-seed mean; drawn as running medians over 9 cycles) and their absolute percentage errors
                       below (running mean over 9 cycles); the MAPE in each panel uses the unsmoothed estimates
  fig_rc_<prot>.pdf    risk-coverage of the uncertainty scores on the all-dataset test cells: MAPE of the retained
                       samples when the most uncertain ones are rejected first

  python paper/make_result_figures.py [--proposed MODEL] [--prot lf pp]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator, MultipleLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "ic_study"))
import causal_ref  # noqa: E402  (test cells' causal reference: ic_study/causal_infer.py)
import make_tables as T  # noqa: E402
from make_figures import OUT, W1, W2, save  # noqa: E402
from figstyle import COLOR, INK, INK2, bar_kw  # noqa: E402  (sets the rcParams)
from mtlsoh.data import BATCHES  # noqa: E402

PROTO_LABEL = {"2C": "2C", "3C": "3C", "R2.5": "R2.5", "R3": "R3", "RW": "RW", "satellite": "Satellite"}
PLAIN = {"Ours": "PI-MTL", "GBR:SRIC": "SRIC-GBR", "GBR:SRICcv": "SRIC-GBR (reduced)", "PINN": "PINN4SOH",
         "GBR:F17": "GBR (16 statistics + $t$)", "ICReg-dh": "SRIC-Net (reduced)", "ICReg-d": "SRIC-Net",
         "ICPINN-dh": "SRIC-PINN (reduced)", "ICPINN-d": "SRIC-PINN", "ICPINN-dh-clip": "SRIC-PINN (reduced), clipped",
         "ICPINN-d-clip": "SRIC-PINN, clipped", "HYB:ICPINN-dh+SRICcv": "SRIC-PINN + GBR (reduced)",
         "MLP": "MLP", "CNN": "CNN", "LSTM": "LSTM", "Transformer": "Transformer"}


def preds(prot, model, setting="all"):
    """stacked 10-seed predictions of the fixed split: (P [seeds, n], y, battery, names, cycle, energy [seeds, n] or
    None); 'HYB:NET+INPUT' = 0.5 * NET + 0.5 * the gradient-boosted trees on INPUT (paper/gbr_baselines.py)"""
    if model.startswith("GBR:"):                      # one deterministic fit (paper/gbr_baselines.py)
        ref = preds(prot, "Ours", setting)
        if ref is None:
            return None
        _, y, bat, names, cyc, _ = ref
        g = json.load(open(os.path.join(HERE, "results", "raw", "gbr_baselines_pred.json")))[T.NORM[prot]][setting][model[4:]]
        gm = {(g["names"][b], int(c)): p for b, c, p in zip(g["battery"], g["cycle"], g["pred"])}
        return np.array([[gm[(names[b], int(c))] for b, c in zip(bat, cyc)]]), y, bat, names, cyc, None
    if model.startswith("HYB:"):
        net, inp = model[4:].split("+", 1)
        r = preds(prot, net, setting)
        if r is None:
            return None
        P, y, bat, names, cyc, _ = r
        g = json.load(open(os.path.join(HERE, "results", "raw", "gbr_baselines_pred.json")))[T.NORM[prot]][setting][inp]
        gm = {(g["names"][b], int(c)): p for b, c, p in zip(g["battery"], g["cycle"], g["pred"])}
        gv = np.array([gm[(names[b], int(c))] for b, c in zip(bat, cyc)])
        return 0.5 * P + 0.5 * gv[None, :], y, bat, names, cyc, None
    sfx = T.SUFFIX[prot]
    pf = "pred.npz"
    if model.endswith("-clip"):                       # inputs clipped to the training range (ic_study/clip_infer.py)
        model, pf = model[:-5], "pred_clip.npz"
    pf = causal_ref.pred_name(model, pf)
    if model in T.REPRO:
        files = [os.path.join(ROOT, "runs", f"table3{sfx}", model, setting, f"seed{s}", "pred.npz") for s in range(10)]
    else:
        d = glob.glob(os.path.join(ROOT, "ic_study", "runs", f"ictest{sfx}", f"{model}@*"))
        if len(d) != 1:
            return None
        files = [os.path.join(d[0], setting, f"seed{s}", pf) for s in range(10)]
    have = [f for f in files if os.path.exists(f)]
    if not have:
        return None
    if len(have) != len(files):      # the figures show ten-seed means: a partial rerun gives no figure
        raise RuntimeError(f"{model} {setting}: {len(have)} of the {len(files)} seeds")
    D = [np.load(f) for f in files]
    P = np.stack([x["y_pred"].astype(np.float64) for x in D])
    E = np.stack([x["energy_test"] for x in D]) if all("energy_test" in x.files for x in D) else None
    return P, D[0]["y_true"].astype(np.float64), D[0]["battery"], [str(n) for n in D[0]["names"]], D[0]["cycle"], E


def fig_cv(prot, models):
    src = T.Source(prot)
    fig, ax = plt.subplots(figsize=(W2, 2.6), constrained_layout=True)
    w = 0.8 / len(models)
    x = np.arange(len(BATCHES))
    for j, m in enumerate(models):
        pb = src.cv_pb(m, T.ens_key(m))      # every model in the form in which it was selected (SRIC networks: ensemble)
        if pb is None:
            continue
        mu = [np.mean([v for n, v in pb.items() if T.PROTO[n] == b]) for b in BATCHES]
        se = [np.std([v for n, v in pb.items() if T.PROTO[n] == b], ddof=1)
              / np.sqrt(sum(T.PROTO[n] == b for n in pb)) for b in BATCHES]
        name = PLAIN.get(m, m)
        ax.bar(x + (j - (len(models) - 1) / 2) * w, mu, w * 0.86, yerr=se, label=name, zorder=2,
               **bar_kw(COLOR.get(name, INK2)))
    ax.set_xticks(x, [PROTO_LABEL[b] for b in BATCHES])
    ax.set_ylabel("CV test MAPE (%)")
    ax.grid(True, axis="y")
    ax.set_xlim(-0.5, len(BATCHES) - 0.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.05)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=min(len(models), 3), handlelength=1.4)
    save(fig, f"fig_cv_{prot}")


def running(f, y, w=9):
    """centred running statistic f over w consecutive cycles (shorter windows at the ends); for display only"""
    h = w // 2
    return np.array([f(y[max(0, i - h): i + h + 1]) for i in range(len(y))])


def fig_traj(prot, proposed, ref="Ours", w=9):
    """per protocol its last test cell (battery 8): the measured SOH (raw) with the two estimates (unsmoothed, light
    dots; running median over w cycles, lines) and, below, their absolute percentage errors (running mean over w cycles); the MAPE in each panel is
    that of the unsmoothed estimates"""
    a, b = preds(prot, proposed), preds(prot, ref)
    if a is None or b is None:
        print("fig_traj: predictions missing", prot)
        return
    Pa, y, bat, names, cyc, _ = a
    Pb = b[0]
    assert np.array_equal(b[1], y)
    na, nb = PLAIN.get(proposed, proposed), PLAIN.get(ref, ref)
    ca, cb = COLOR.get(na, INK2), COLOR.get(nb, INK2)
    cells = []
    for proto in BATCHES:
        i = [j for j, n in enumerate(names) if T.PROTO.get(n) == proto][-1]   # the protocol's last test cell
        s = bat == i
        ea, eb = Pa[:, s].mean(0), Pb[:, s].mean(0)                         # 10-seed mean (one fit for the trees)
        cells.append((proto, names[i], cyc[s], y[s], ea, eb, running(np.median, ea, w), running(np.median, eb, w)))
    lo = min(min(c[3].min(), c[6].min(), c[7].min()) for c in cells) - 0.01
    hi = max(max(c[3].max(), c[6].max(), c[7].max()) for c in cells) + 0.01
    fig = plt.figure(figsize=(W2, 5.0), layout="constrained")
    for r, sf in enumerate(fig.subfigures(2, 1, hspace=0.02)):
        axs = sf.subplots(2, 3, sharex="col", gridspec_kw=dict(height_ratios=[2.2, 1]))
        for c in range(3):
            proto, name, k, yt, ea, eb, sa, sb = cells[3 * r + c]
            ax, ex = axs[0, c], axs[1, c]
            ape_a, ape_b = 100 * np.abs(ea - yt) / yt, 100 * np.abs(eb - yt) / yt
            print(f"fig_traj {prot} {proto} {name}: {na} {ape_a.mean():.3f}  {nb} {ape_b.mean():.3f}")
            ax.plot(k, yt, color=COLOR["measured"], lw=2.4, solid_capstyle="round", zorder=1)
            for e, col in ((eb, cb), (ea, ca)):                          # unsmoothed estimates, light, behind
                ax.plot(k, e, ls="none", marker="o", ms=0.9, mew=0, color=col, alpha=0.35, zorder=1.5)
            ax.plot(k, sb, color=cb, lw=0.9, ls=DASH, zorder=2)          # line styles: readable in greyscale
            ax.plot(k, sa, color=ca, lw=0.9, zorder=3)
            ex.plot(k, running(np.mean, ape_b, w), color=cb, lw=0.9, ls=DASH, zorder=2)
            ex.plot(k, running(np.mean, ape_a, w), color=ca, lw=0.9, zorder=3)
            ax.text(0.03, 0.04, f"{na}: {ape_a.mean():.2f}%\n{nb}: {ape_b.mean():.2f}%", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=8, color=INK, linespacing=1.3)
            ax.set_title(f"({'abcdef'[3 * r + c]}) {PROTO_LABEL[proto]}, battery {name.rsplit('-', 1)[-1]}")
            ax.set_ylim(lo, hi)
            ax.yaxis.set_major_locator(MultipleLocator(0.05))
            ax.tick_params(labelleft=c == 0)
            ex.set_ylim(0, None)
            ex.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            ex.set_xlabel("Cycle index")
            for x in (ax, ex):
                x.grid(True, axis="both")
        axs[0, 0].set_ylabel("SOH")
        axs[1, 0].set_ylabel("APE (%)")
    handles = [Line2D([], [], color=COLOR["measured"], lw=2.4), Line2D([], [], color=ca, lw=1.6),
               Line2D([], [], color=cb, lw=1.6, ls=DASH)]
    fig.legend(handles, ["SOH label", na, nb], loc="outside upper center", ncol=3, handlelength=2.2)
    save(fig, f"fig_traj_{prot}")


DASH = (0, (3.2, 1.4))


def risk_coverage(score, err, grid):
    order = np.argsort(score, kind="stable")
    e = err[order]
    return np.array([e[:max(1, int(round(c * len(e))))].mean() for c in grid])


def fig_rc(prot, proposed, monitor="ICPINN-dh", ref="Ours"):
    """risk-coverage of the proposed model's score (trees: disagreement with the seed ensemble of `monitor`,
    paper/uq_trees.py; network: seed spread) and of PI-MTL's scores (seed spread, DAGMM energy)"""
    a, b = preds(prot, proposed), preds(prot, ref)
    if a is None or b is None:
        print("fig_rc: predictions missing", prot)
        return
    curves = []
    if proposed.startswith("GBR:"):
        n = preds(prot, monitor)
        if n is None:
            print("fig_rc: monitor predictions missing", prot)
            return
        nm = {(n[3][bb], int(c)): v for bb, c, v in zip(n[2], n[4], n[0].mean(0))}
        g, y = a[0][0], a[1]
        ens = np.array([nm[(a[3][bb], int(c))] for bb, c in zip(a[2], a[4])])
        err = 100 * np.abs(g - y)               # absolute error in SOH percentage points, as in the tables
        c0 = COLOR.get(PLAIN.get(proposed, proposed), INK2)
        curves += [(f"{PLAIN.get(proposed, proposed)}: disagreement", np.abs(g - ens), err, c0, "-", 1.3),
                   (f"{PLAIN.get(proposed, proposed)}: oracle", err, err, c0, ":", 0.9)]
    else:
        P, y = a[0], a[1]
        err = 100 * np.abs(P.mean(0) - y)
        c0 = COLOR.get(PLAIN.get(proposed, proposed), INK2)
        curves += [(f"{PLAIN.get(proposed, proposed)}: seed spread", P.std(0), err, c0, "-", 1.3),
                   (f"{PLAIN.get(proposed, proposed)}: oracle", err, err, c0, ":", 0.9)]
    Pb, yb, Eb = b[0], b[1], b[5]
    errb = 100 * np.abs(Pb.mean(0) - yb)
    c1 = COLOR.get(PLAIN.get(ref, ref), INK2)
    curves.append((f"{PLAIN.get(ref, ref)}: seed spread", Pb.std(0), errb, c1, "-", 1.3))
    if Eb is not None:
        curves.append((f"{PLAIN.get(ref, ref)}: DAGMM energy", Eb.mean(0), errb, c1, (0, (4, 1.6)), 1.3))
    grid = np.linspace(0.05, 1.0, 96)
    fig, ax = plt.subplots(figsize=(W1, 2.9), constrained_layout=True)
    for lab, score, e, col, ls, lw in curves:
        ax.plot(grid, risk_coverage(score, e, grid), color=col, ls=ls, lw=lw, label=lab)
    ax.set(xlabel="Coverage (fraction of samples kept)", ylabel="MAE of kept samples (SOH % points)",
           xlim=(0.05, 1.0))
    ax.grid(True, axis="both")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.05)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=1, handlelength=2.2)
    save(fig, f"fig_rc_{prot}")


def condition_label(setting):
    if setting.startswith("pair:"):
        return " + ".join(PROTO_LABEL[name] for name in setting.split(":")[1].split("+"))
    _, batch, condition = setting.split(":")
    charge, discharge = condition.split("_")
    if batch == "TJU-NCMNCA":
        return f"Blend, {discharge}C"
    temperature, rate = charge.removeprefix("CY").split("-")
    rate = {"025": "0.25", "05": "0.5", "1": "1"}[rate]
    return f"{batch[4:]} {temperature}$^\\circ$C, {rate}C"


def fig_contrasts():
    fig, axes = plt.subplots(1, 2, figsize=(W2, 3.32), sharex=True)
    fig.subplots_adjust(left=0.184, right=0.985, bottom=0.15, top=0.825, wspace=0.82)
    for axis, data, prefix, title in zip(axes, T.all_record_results(), ("pair:", "loco:"),
                                        ("(a) XJTU", "(b) TJU")):
        settings = {name: row for name, row in data["settings"].items() if name.startswith(prefix)}
        positions = np.arange(len(settings))
        axis.set(yticks=positions, yticklabels=[condition_label(name) for name in settings],
                 ylim=(len(settings) - 0.4, -0.6), xlim=(-2.08, 2.08), xticks=range(-2, 3), title=title)
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="y")
        axis.axvline(0, color=INK2, linewidth=0.8)
        tree = "GBR:" if prefix == "loco:" else ""
        for variant, label, offset, marker, color in [
            ("SRICnoref", "Add early reference", -0.21, "o", COLOR["PI-MTL"]),
            ("SRICq", "Resolve charge by voltage", 0.21, "s", COLOR["SRIC-GBR"]),
        ]:
            gains = [row[tree + variant]["all"] - row[tree + "SRIC"]["all"] for row in settings.values()]
            task = "transfer" if tree else "pairs"
            contrast = data["summary"][tree + variant][task]["vs_" + tree + "SRIC_all"]
            if len(gains) != contrast["n"] or not np.isclose(np.mean(gains), contrast["mean"]):
                raise ValueError(f"Transfer rows disagree with the {title} summary for {variant}")
            axis.hlines(positions + offset, 0, gains, color=color, lw=0.85)
            axis.scatter(gains, positions + offset, color=color, marker=marker, label=label, s=12, zorder=3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, handlelength=1)
    fig.supxlabel("Reduction in transfer MAPE (percentage points)", fontsize=8.5, fontweight="bold")
    save(fig, "fig_contrasts")


def fig_sensor():
    """XJTU CV error of the trees with errors added to the voltage records of the test cells (paper/sensor_error.py)"""
    with open(os.path.join(HERE, "results", "sensor_error.json")) as source:
        res = json.load(source)["scenarios"]
    lines = [("F17", "17 inputs", COLOR["GBR (16 statistics + $t$)"], "^", ":"),
             ("SRICnoref", "No early reference", COLOR["PI-MTL"], "o", "--"),
             ("SRICq", "Window total", COLOR["Transformer"], "D", "-."),
             ("SRIC", "SRIC-GBR", COLOR["SRIC-GBR"], "s", "-")]
    offset = [(v, f"V{v:+d}" if v else "none") for v in (-5, -2, -1, 0, 1, 2, 5)]
    noise = [(v, f"nV{v}" if v else "none") for v in (0, 0.1, 0.2, 0.5, 1.0)]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.35), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.985, bottom=0.19, top=0.8, wspace=0.1)
    for axis, points, title, xlabel in ((axes[0], offset, "(a) Offset", "Voltage offset (mV)"),
                                        (axes[1], noise, "(b) Noise", "SD of added voltage noise (mV)")):
        for model, label, color, marker, style in lines:
            axis.plot([x for x, _ in points], [res[key][model]["cv"]["mape"] for _, key in points], color=color,
                      marker=marker, linestyle=style, label=label)
        axis.set(title=title, xlabel=xlabel, xticks=[-5, -2, 0, 2, 5] if points is offset else [0, 0.2, 0.5, 1])
        axis.grid(axis="y")
    axes[0].set(ylabel="CV MAPE (%)", ylim=(0.75, 1.15))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4)
    save(fig, "fig_sensor")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposed", default="ICReg-dh")
    ap.add_argument("--baseline", default=None, help="best reproduced baseline other than PI-MTL (default: lowest CV MAPE)")
    ap.add_argument("--prot", nargs="+", default=["lf", "pp"])
    ap.add_argument("--extra", default="ICPINN-dh", help="a further model shown in the CV figure")
    ap.add_argument("--uq-model", default=None, help="model of the risk-coverage figure (default: the proposed one)")
    ap.add_argument("--monitor", default="ICPINN-dh", help="network whose disagreement with the trees is their score")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if "lf" in a.prot:
        fig_contrasts()
        fig_sensor()
    for prot in a.prot:
        src = T.Source(prot)
        base = a.baseline or min((m for m in T.REPRO if m != "Ours" and src.cv_mape(m) is not None),
                                 key=src.cv_mape, default="LSTM")
        fig_cv(prot, [a.proposed, "Ours", base, "GBR:F17"] + ([a.extra] if a.extra != a.proposed else []))
        fig_traj(prot, a.proposed)
        fig_rc(prot, a.uq_model or a.proposed, a.monitor)
    print("written", sorted(f for f in os.listdir(OUT) if f.endswith(".pdf")))


if __name__ == "__main__":
    main()
