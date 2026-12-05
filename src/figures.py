import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import PAPER, RESULTS
import fast
from certificate import charges
import certify_eval as E
from certify_eval import self_score

FIG = PAPER / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
COL = 3.5

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "lines.linewidth": 1.2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .4,
})


def trajectory(path, proposal, alpha, out):
    z = np.load(path)
    y, o, b, q = z["truth"], z["t"].astype(np.int64), z["frozen"], z[proposal]
    s = E.realized_scale(b, y, o, self_score(b))
    budget = alpha * np.cumsum(s)
    curves = {}
    lams = {}
    for ctrl in ("full", "myopic", "exact"):
        a, lam, _ = fast.certify(b, q, y, o, s, alpha, ctrl)
        curves[ctrl] = np.cumsum(charges(a, b, y))
        lams[ctrl] = lam
    days = (o - o[0]) / 24.
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL, 2.9), sharex=True,
                                 gridspec_kw=dict(height_ratios=(2.2, 1), hspace=.12))
    ax.plot(days, budget, color=INK, ls="--", lw=1., label="Allowance $B_k$")
    style = dict(full=(BLUE, "-", "Unconstrained"), myopic=(ORANGE, "-.", "Myopic budget"),
                 exact=(AQUA, "-", r"\textsc{Cert}"))
    for k, (c, ls, lab) in style.items():
        ax.plot(days, curves[k], color=c, ls=ls, label=lab.replace(r"\textsc{Cert}", "CERT"))
    top = max(budget.max(), curves["exact"].max()) * 3
    lo = min(c.min() for c in curves.values())
    ax.set_ylim(min(lo, -0.05 * top), top)
    ax.set_ylabel("Cumulative excess loss")
    end = curves["full"][-1] / max(budget[-1], 1e-12)
    ax.annotate(f"Unconstrained ends at {end:.0f}x the allowance", xy=(days[-1], top), xycoords="data",
                xytext=(0, -2), textcoords="offset points", ha="right", va="top", fontsize=7, color=INK2)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.55, .87), ncol=2,
               frameon=False)
    bx.plot(days, lams["exact"], color=AQUA, lw=.8)
    bx.set_ylim(-.05, 1.05)
    bx.set_ylabel(r"CERT $\lambda_k$")
    bx.set_xlabel("Days since start of test period")
    fig.align_ylabels((ax, bx))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    viol = {k: int(np.sum(v > budget * (1 + 1e-9) + 1e-12)) for k, v in curves.items()}
    return viol


def reserve_gap(csv, out):
    d = pd.read_csv(csv)
    d["domain"] = np.where(d.dataset == "river", "River", "Public")
    g = d.groupby(["domain", "proposal"])[["sep", "vin", "w1", "exact"]].sum()
    g = g.div(g["sep"], axis=0)
    from analyze_eval import ORDER, PNAMES
    fig, axes = plt.subplots(1, 2, figsize=(2 * COL, 2.4), sharey=True)
    ypos = np.arange(len(ORDER))[::-1]
    for ax, dom in zip(axes, ("Public", "River")):
        x = g.loc[dom].reindex(ORDER)
        ax.scatter(x.vin, ypos, marker="s", s=14, color=ORANGE, label="Per-forecast", zorder=3)
        ax.scatter(x.w1, ypos, marker="^", s=16, color=BLUE, label="Transport (W1)", zorder=3)
        ax.scatter(x.exact, ypos, marker="o", s=16, color=AQUA, label="Exact", zorder=4)
        ax.axvline(1, color=INK2, lw=.6)
        ax.set_title(dom, color=INK)
        ax.set_xlabel("Reserve relative to separate reservation")
        ax.set_xlim(np.floor((g[["vin", "w1", "exact"]].values.min() - .02) * 20) / 20, 1.01)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([PNAMES[p] for p in ORDER])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(.55, .98), ncol=3, frameon=False)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return g


def stride_plot(csv, out):
    d = pd.read_csv(csv)
    if "group" in d:
        d = d[d.group == "ETTh"]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75), sharey=False, gridspec_kw=dict(wspace=.38))
    for ax, (col, title) in zip(axes, (("t240", "First 10 days"), ("all", "Whole test period"))):
        for (delay, c, mk) in ((0, BLUE, "o"), (24, ORANGE, "s")):
            x = d[(d.delay == delay) & (d.alpha == .02)].sort_values("stride")
            ax.plot(x.stride, x[col], color=c, marker=mk, ms=3.5, lw=1., label=f"delay {delay}")
        ax.axhline(0, color=INK2, lw=.6)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 12, 24])
        ax.set_xticklabels(["1", "2", "4", "8", "12", "24"])
        ax.set_xlabel("Stride")
        ax.set_title(title, color=INK)
    axes[0].set_ylabel("Exact $-$ separate (pp)")
    axes[0].legend(frameon=False, fontsize=6.5, handlelength=1.5)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def concept(out):
    b = np.array([3., 0., 0.])
    a = np.array([0., 1., 1.])
    y = np.linspace(-2, 5, 701)
    e = np.abs(y[:, None] - a) - np.abs(y[:, None] - b)
    phi = e.sum(1)
    sep = np.sum(np.abs(a - b))
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    for j, (c, ls) in enumerate(((BLUE, "--"), (ORANGE, ":"), (ORANGE, ":"))):
        if j == 2:
            continue
        lab = "vintage 1 ($b=3$, $a=0$)" if j == 0 else "vintage 2 $=$ vintage 3 ($b=0$, $a=1$)"
        ax.plot(y, e[:, j], color=c, ls=ls, lw=1., label=lab)
    ax.plot(y, phi, color=AQUA, lw=1.8, label=r"pooled excess $\Phi(y)$")
    anchors = np.unique(b)
    ax.scatter(anchors, np.abs(anchors[:, None] - a).sum(1) - np.abs(anchors[:, None] - b).sum(1),
               color=AQUA, s=22, zorder=5, edgecolor="white", linewidth=.8)
    ax.axhline(phi.max(), color=INK, lw=.8)
    ax.axhline(sep, color=INK2, lw=.8, ls="-.")
    ax.text(.55, phi.max() + .15, "exact reserve $J=1$", ha="left", va="bottom", fontsize=7, color=INK)
    ax.text(-1.9, sep - .15, "separate reserve $=5$", ha="left", va="top", fontsize=7, color=INK2)
    ax.set_xlabel("outcome $y$")
    ax.set_ylabel("excess loss")
    ax.set_ylim(-5.5, 5.8)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.55, .9), ncol=2,
               frameon=False, fontsize=6.5)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="river/new29_07301110.npz")
    ap.add_argument("--proposal", default="joint_raw")
    ap.add_argument("--alpha", type=float, default=.02)
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    concept(FIG / "concept.pdf")
    gap = RESULTS / "certified_reserve_gap_s4.csv"
    if gap.exists():
        print(reserve_gap(gap, FIG / "reserve_gap.pdf").round(3).to_string())
    st = RESULTS / "certified_analysis_s4" / "stride.csv"
    if st.exists() and pd.read_csv(st).get("t240", pd.Series(dtype=float)).notna().any():
        stride_plot(st, FIG / "stride.pdf")
    if args.site:
        path = RESULTS / "certified_proposals_s4" / args.site
        print(trajectory(path, args.proposal, args.alpha, FIG / "trajectory.pdf"))


if __name__ == "__main__":
    main()
