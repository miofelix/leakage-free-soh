"""Common style of the paper's figures.

Serif lettering (Times New Roman, or the metric-compatible Liberation Serif) with bold labels and tick labels; one
colour per model in every figure, from the Okabe-Ito hues (checked for colour-vision deficiency), SRIC-GBR in
vermilion; light bar fills with a darker edge of the same hue; thin error bars; a light grid on the value axis only.
Figures are written as vector PDF at their printed size with TrueType fonts embedded (no Type 3 fonts, no raster
content): the figures of the article at the text width of the manuscript (sn-jnl, 372 pt = 130.9 mm), so that their
8-8.5 pt lettering prints at that size, and single-column figures at 84 mm.
"""
from __future__ import annotations

import colorsys

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

MM = 1 / 25.4
W2, W1 = 372 / 72.27, 84 * MM          # inches: the manuscript's text width (372 pt) and Springer's single column
INK, INK2, GRID, LIGHT = "#24313A", "#5D6977", "#E3E7EA", "#EEF1F4"

# one colour per model, the same in every figure (the trees on the 17 statistics, a reference, in slate grey); the
# reproduced baselines other than PI-MTL and PINN4SOH appear one at a time (the best of them) and share a colour; the
# measured SOH is a broad light ribbon under the estimates
COLOR = {"SRIC-GBR": "#D55E00", "PI-MTL": "#0072B2", "PINN4SOH": "#CC79A7", "SRIC-PINN (reduced)": "#E69F00",
         "GBR (16 statistics + $t$)": "#7A8793", "Transformer": "#009E73", "LSTM": "#009E73", "MLP": "#009E73",
         "CNN": "#009E73", "measured": "#BCC4CB"}
# categories that are not models (protocols of XJTU, in the order of mtlsoh.data.BATCHES)
CAT = ["#0072B2", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#D55E00"]


def _serif() -> list[str]:
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in have]


def use() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": _serif(), "mathtext.fontset": "stix", "mathtext.default": "it",
        "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.labelweight": "bold", "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 4, "axes.labelpad": 3,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3,
        "ytick.major.size": 3, "xtick.minor.visible": False, "ytick.minor.visible": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRID,
        "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.3, "lines.markersize": 3.5,
        "legend.frameon": False, "legend.handlelength": 1.8, "legend.handletextpad": 0.5, "legend.columnspacing": 1.4,
        "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3, "hatch.linewidth": 0.6,
        "errorbar.capsize": 2, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def tint(color, share: float = 0.5):
    """the colour mixed with white (share = fraction of the colour), as an opaque fill"""
    r, g, b, _ = mcolors.to_rgba(color)
    return tuple(1 - share * (1 - c) for c in (r, g, b)) + (1.0,)


def shade(color):
    """an opaque darker shade of the same hue, for edges"""
    r, g, b, _ = mcolors.to_rgba(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return colorsys.hls_to_rgb(h, min(0.38, l * 0.7), s) + (1.0,)


def bar_kw(color) -> dict:
    return dict(color=tint(color), edgecolor=shade(color), linewidth=0.9,
                error_kw=dict(ecolor=INK, elinewidth=0.7, capsize=2, capthick=0.7))


def finish(fig) -> None:
    """bold tick labels and legend texts (labels and titles are bold through the rcParams)"""
    for ax in fig.axes:
        for t in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
            t.set_fontweight("bold")
        if ax.get_legend() is not None:
            for t in ax.get_legend().get_texts():
                t.set_fontweight("bold")
    for leg in fig.legends:
        for t in leg.get_texts():
            t.set_fontweight("bold")


def save(fig, path: str) -> None:
    """vector PDF only"""
    finish(fig)
    fig.savefig(path)
    plt.close(fig)


use()
