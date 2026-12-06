import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from paths import PAPER, RESULTS

FIG = PAPER / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino Linotype", "TeX Gyre Pagella", "URW Palladio L", "Palatino", "DejaVu Serif"],
    "mathtext.fontset": "custom", "mathtext.rm": "serif", "mathtext.it": "serif:italic",
    "mathtext.bf": "serif:bold", "font.size": 8, "pdf.fonttype": 42,
})
W, H = 3.5, 1.82
INK = "#1A1A1A"
DARK = "#3F4A54"
ORANGE = "#C25A14"
TEAL = "#127254"
PURPLE = "#5B3C9A"
RED = "#B42318"
STRIP = .2
ALPHA = .02


def gains():
    d = pd.concat((pd.read_csv(f) for f in glob.glob(str(RESULTS / "certified_eval_s4_realized_cache" / "*.csv"))),
                  ignore_index=True)
    x = d[(d.proposal == "ft_full") & (d.controller == "full") & (d.clock == "label") & (d.delay == 0)
          & np.isclose(d.alpha, ALPHA)]
    const = json.loads((RESULTS / "certified_analysis_s4" / "constant_series.json").read_text())
    g = 100 * (x.frozen - x.pinball) / x.frozen
    return np.sort(g[~x.site.isin(const)].to_numpy())


def violations():
    r = pd.read_csv(RESULTS / "certified_analysis_s4" / "robustness.csv")
    r = r[(r.study == "main") & (r.domain == "all") & np.isclose(r.alpha, ALPHA)].set_index("controller")
    return r


def card(fig, ax, x, y, w, h, title, color):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=color, lw=.9, zorder=1))
    ax.add_patch(Rectangle((x, y + h - STRIP), w, STRIP, facecolor=color, edgecolor=color, lw=.9, zorder=2))
    ax.text(x + w / 2, y + h - STRIP / 2, title, fontsize=7.6, color="white", fontweight="bold", ha="center",
            va="center", zorder=3)


def inset(fig, x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(DARK)
        a.spines[s].set_linewidth(.7)
    a.tick_params(colors=INK, labelsize=7, width=.7, length=2.5, pad=1.5)
    a.set_facecolor("none")
    return a


def draw(out):
    g = gains()
    r = violations()
    mean, harm, worst = g.mean(), 100 * (g < 0).mean(), g.min()
    ft = pd.read_csv(RESULTS / "certified_analysis_s4" / "robustness.csv")
    ft = ft[(ft.study == "ft_full") & (ft.domain == "all") & np.isclose(ft.alpha, ALPHA)].set_index("controller").loc["full"]
    assert abs(mean - ft["mean"]) < 1e-6 and abs(harm - ft["harm"]) < 1e-6 and abs(worst - ft["worst"]) < 1e-6
    assert r.loc["exact", "viol"] == 0

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    card(fig, ax, .02, .02, 1.71, H - .04, "(a) Fine-tuning Chronos-2", ORANGE)
    card(fig, ax, 1.79, .02, 1.69, H - .04, "(b) Heuristic safeguards", PURPLE)

    a = inset(fig, .38, .33, 1.28, 1.16)
    idx = np.arange(len(g))
    a.bar(idx, g, width=1., color=np.where(g < 0, RED, TEAL), edgecolor="none")
    a.axhline(0, color=DARK, lw=.7)
    a.axhline(mean, color=INK, lw=.9, ls=(0, (3, 1.6)))
    a.set_xlim(-1, len(g))
    a.set_ylim(-70, 100)
    a.set_yticks([-50, 0, 50, 100])
    a.set_xticks([])
    a.set_ylabel("gain over frozen (%)", fontsize=7.4, labelpad=1.5, color=INK)
    a.set_xlabel("series, sorted by gain", fontsize=7.4, labelpad=2, color=INK)
    a.text(3, mean + 6, f"mean +{mean:.1f}%", fontsize=7.4, color=INK, ha="left", va="bottom")
    a.text(14, -38, f"worse on {harm:.0f}% of series,", fontsize=7.2, color=RED, ha="left", va="center")
    a.text(14, -55, f"by up to {-worst:.0f}%", fontsize=7.2, color=RED, ha="left", va="center")

    b = inset(fig, 2.53, .33, .62, 1.16)
    names = [("full", "Unconstrained"), ("ogd", "OGD"), ("myopic", "Myopic budget"), ("realized", "Realized budget"),
             ("exact", "CERT")]
    vals = np.array([r.loc[c, "viol"] for c, _ in names])
    ys = np.arange(len(names))[::-1]
    b.barh(ys, vals, height=.62, color=[RED] * 4 + [TEAL], edgecolor="none")
    b.set_yticks(ys)
    b.set_yticklabels([n for _, n in names], fontsize=7.2)
    b.get_yticklabels()[-1].set_color(TEAL)
    b.get_yticklabels()[-1].set_fontweight("bold")
    b.tick_params(axis="y", length=0, pad=2)
    b.set_xlim(0, 100)
    b.set_xticks([0, 50, 100])
    b.set_xlabel("pairs over budget (%)", fontsize=7.4, labelpad=2, color=INK)
    for y, v in zip(ys, vals):
        b.text(v + 3, y, "0" if v == 0 else f"{v:.0f}%", fontsize=7.4, va="center", ha="left",
               color=TEAL if v == 0 else INK, fontweight="bold" if v == 0 else "normal")

    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return dict(mean=round(mean, 2), harm=round(harm, 1), worst=round(worst, 1),
                viol={c: round(float(r.loc[c, "viol"]), 1) for c, _ in names})


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=FIG / "motivation.pdf")
    print(draw(p.parse_args().out))
