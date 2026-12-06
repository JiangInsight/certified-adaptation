import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import PAPER, RESULTS
import fast
from certificate import charges, pinball
import certify_eval as E
from certify_eval import self_score

FIG = PAPER / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, SHADE = "#191919", "#666666", "#e3e3e3", "#fdf1ed"
COL = 3.5

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino Linotype", "TeX Gyre Pagella", "URW Palladio L", "Palatino", "DejaVu Serif"],
    "mathtext.fontset": "custom", "mathtext.rm": "serif", "mathtext.it": "serif:italic",
    "mathtext.bf": "serif:bold", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "axes.titlepad": 4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": .6, "ytick.major.width": .6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1.2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": .5,
})


def concept(out):
    b = np.array([3., 0., 0.])
    a = np.array([0., 1., 1.])
    y = np.linspace(-2, 5, 701)
    e = np.abs(y[:, None] - a) - np.abs(y[:, None] - b)
    phi = e.sum(1)
    anchors = np.unique(b)
    at = (np.abs(anchors[:, None] - a) - np.abs(anchors[:, None] - b)).sum(1)
    sep = float(np.sum(np.abs(a - b)))
    w1 = float(np.sum(np.abs(np.sort(a) - np.sort(b))))
    exact = float(max(0., at.max()))
    colors = [BLUE, ORANGE, ORANGE]
    fig = plt.figure(figsize=(COL, 2.75))
    gs = fig.add_gridspec(2, 2, width_ratios=[3.1, 1], height_ratios=[1, 2.1], hspace=.32, wspace=.1)
    ax0 = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0], sharex=ax0)
    bx = fig.add_subplot(gs[1, 1], sharey=ax)
    for v, z in enumerate(anchors):
        for w in (ax0, ax):
            w.axvline(z, color=INK2, lw=.6, ls=(0, (1, 2)), zorder=1)
    rows = [2.6, 1.6, .6]
    for j in range(3):
        ax0.annotate("", xy=(a[j], rows[j]), xytext=(b[j], rows[j]),
                     arrowprops=dict(arrowstyle="-|>", color=colors[j], lw=1.1, shrinkA=3.5, shrinkB=3.5, mutation_scale=7))
        ax0.scatter([b[j]], [rows[j]], s=20, facecolor="white", edgecolor=colors[j], linewidth=1., zorder=4)
        ax0.scatter([a[j]], [rows[j]], s=20, color=colors[j], edgecolor="white", linewidth=.6, zorder=4)
    ax0.text(3.22, rows[0], r"reference $b$", va="center", fontsize=6.5, color=INK2)
    ax0.text(-.15, rows[0], r"issued $a$", va="center", ha="right", fontsize=6.5, color=INK2)
    ax0.set_yticks(rows)
    ax0.set_yticklabels(["Vintage 1", "Vintage 2", "Vintage 3"])
    ax0.set_ylim(0, 3.2)
    ax0.tick_params(axis="x", labelbottom=False)
    ax0.grid(False)
    ax0.set_title("(a) Revisions of one target", loc="left")
    ax.axvspan(-2, 0, color=ORANGE, alpha=.08, lw=0, zorder=0)
    ax.axvspan(3, 5, color=BLUE, alpha=.08, lw=0, zorder=0)
    ax.text(-1, 4.6, "worst case\nof vintages\n2 and 3", ha="center", va="center", fontsize=6, color=INK2, linespacing=1.)
    ax.text(4, 4.6, "worst case\nof vintage 1", ha="center", va="center", fontsize=6, color=INK2, linespacing=1.)
    ax.plot(y, e[:, 0], color=BLUE, ls="--", lw=1., label="Vintage 1")
    ax.plot(y, e[:, 1], color=ORANGE, ls=":", lw=1.3, label="Vintages 2 and 3")
    ax.plot(y, phi, color=AQUA, lw=2., label=r"Pooled excess $\Phi$")
    ax.scatter(anchors, at, s=26, color=AQUA, edgecolor="white", linewidth=.9, zorder=5)
    ax.text(4, 2.05, "exact reserve\n" + r"$J=1$", ha="center", va="center", fontsize=6.5, color=INK, linespacing=1.)
    ax.set_xlim(-2, 5)
    ax.set_ylim(-3.6, 5.9)
    ax.set_yticks([-3, -1, 1, 3, 5])
    ax.set_xticks(range(-2, 6))
    ax.set_xlabel(r"Outcome $y$")
    ax.set_ylabel("Excess loss")
    ax.set_title("(b) Excess loss", loc="left")
    names = [r"$J^{\rm sep}$", r"$J^{\rm pf}$", r"$J^{\rm W1}$", r"$J$"]
    vals = [sep, sep, w1, exact]
    xs = np.arange(4)
    bx.bar(xs, vals, width=.62, color=[GRID, GRID, GRID, AQUA], edgecolor=[INK2, INK2, INK2, AQUA], linewidth=.6, zorder=3)
    for x, v in zip(xs, vals):
        bx.text(x, v + .15, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    bx.set_xticks(xs)
    bx.set_xticklabels(names, fontsize=7)
    bx.tick_params(axis="y", labelleft=False)
    bx.tick_params(axis="x", length=0)
    bx.grid(axis="x", visible=False)
    bx.axhline(0, color=INK2, lw=.6)
    bx.set_xlim(-.6, 3.6)
    bx.set_title("(c) Reserves", loc="left")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(.5, .0), ncol=3, handlelength=2.2, columnspacing=1.2)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def trajectory(path, proposal, alpha, out, xmax=None):
    z = np.load(path)
    y, o, b, q = z["truth"], z["t"].astype(np.int64), z["frozen"], z[proposal]
    s = E.realized_scale(b, y, o, self_score(b))
    budget = alpha * np.cumsum(s)
    m = np.isfinite(y)
    lref = np.where(m, pinball(b, np.where(m, y, 0.)), 0.).sum() / y.shape[1]
    gap, lam, gain = {}, {}, {}
    for ctrl in ("full", "realized", "myopic", "exact"):
        a, lam[ctrl], _ = fast.certify(b, q, y, o, s, alpha, ctrl)
        cum = np.cumsum(charges(a, b, y))
        gap[ctrl] = 100 * (cum - budget) / budget[-1]
        gain[ctrl] = -100 * cum[-1] / lref
    days = (o - o[0]) / 24.
    xmax = days[-1] if xmax is None else xmax
    win = days <= xmax
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL, 2.75), sharex=True,
                                 gridspec_kw=dict(height_ratios=(2.2, 1), hspace=.12))
    hi = 1.15 * max(gap[k][win].max() for k in gap)
    lo = 1.08 * min(gap[k][win].min() for k in gap)
    ax.axhspan(0, hi, color=SHADE, lw=0, zorder=0)
    ax.axhline(0, color=INK, lw=.7)
    ax.plot(days, gap["full"], color=INK2, lw=.8, label="Unconstrained")
    ax.plot(days, gap["realized"], color=BLUE, ls="--", lw=1., label="Realized")
    ax.plot(days, gap["myopic"], color=ORANGE, ls="-.", lw=1., label="Myopic")
    ax.plot(days, gap["exact"], color=AQUA, lw=1.6, label="CERT")
    ax.text(.985 * xmax, hi * .94, "Budget violated", ha="right", va="top", fontsize=7, color=INK2)
    ax.text(.015 * xmax, lo * .94, "Within budget", ha="left", va="bottom", fontsize=7, color=INK2)
    ax.set_ylim(lo, hi)
    ax.set_ylabel("Excess $-$ allowance (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=4, handlelength=1.9, columnspacing=.9)
    day = np.floor(days).astype(int)
    cnt = np.bincount(day)
    keep = cnt > 0
    mean = np.bincount(day, lam["exact"])[keep] / cnt[keep]
    x = np.arange(len(cnt))[keep]
    bx.fill_between(x, 0, mean, step="mid", color=AQUA, alpha=.35, lw=0)
    bx.step(x, mean, where="mid", color=AQUA, lw=.8)
    bx.set_ylim(0, 1.05)
    bx.set_yticks([0, .5, 1])
    bx.set_ylabel(r"Daily mean $\lambda_k$")
    bx.set_xlabel("Days since the start of the test period")
    bx.set_xlim(0, xmax)
    fig.align_ylabels((ax, bx))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    eps = 1e-9 * budget[-1]
    stats = {k: dict(violated_issues=int(np.sum(v > eps)), issues=len(v), max_gap_pct=round(float(v.max()), 2),
                     last_violation_day=round(float(days[v > eps].max()), 1) if np.any(v > eps) else None,
                     mean_lambda=round(float(lam[k].mean()), 3), gain_pct=round(float(gain[k]), 2))
             for k, v in gap.items()}
    dep = np.abs(q - b).mean((1, 2))
    peak = int(np.argmax(np.where(win, dep, -np.inf)))
    stats["peak"] = dict(day=round(float(days[peak]), 2), departure_ratio=round(float(dep[peak] / np.median(dep)), 0),
                         cert_lambda=round(float(lam["exact"][peak]), 2))
    for k in ("realized", "myopic", "exact"):
        after = np.arange(len(days)) > peak
        stop = np.where(after & (lam[k] == 0))[0]
        if len(stop):
            back = np.where((np.arange(len(days)) > stop[0]) & (lam[k] > .5))[0]
            stats[k]["stopped_day"] = round(float(days[stop[0]]), 2)
            stats[k]["resumed_day"] = round(float(days[back[0]]), 2) if len(back) else None
        full = np.where(after & (lam[k] >= 1))[0]
        stats[k]["full_again_day"] = round(float(days[full[0]]), 2) if len(full) else None
    post = (np.arange(len(days)) >= peak) & win
    stats["exact"]["multipliers_from_peak"] = [round(float(v), 2) for v in lam["exact"][peak:peak + 4]]
    stats["exact"]["cut_days"] = [int(d) for d in x[(x >= days[peak] - 1) & (x <= xmax) & (mean < .9)]]
    j = int(np.argmax(np.where(post, gap["exact"], -np.inf)))
    stats["exact"]["closest_after_peak"] = dict(day=round(float(days[j]), 2), gap_pct=round(float(gap["exact"][j]), 2))
    stats["full"]["max_day"] = round(float(days[int(np.argmax(gap["full"]))]), 2)
    return stats


def reserve_gap(csv, out):
    d = pd.read_csv(csv)
    d["domain"] = np.where(d.dataset == "river", "River", "Public")
    g = d.groupby(["domain", "proposal"])[["sep", "vin", "w1", "exact"]].sum()
    g = g.div(g["sep"], axis=0)
    from analyze_eval import ORDER, PNAMES
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.75), sharey=True, gridspec_kw=dict(wspace=.1))
    ypos = np.arange(len(ORDER))[::-1]
    lo = np.floor((g[["vin", "w1", "exact"]].values.min() - .01) * 20) / 20
    for ax, dom, title in zip(axes, ("Public", "River"), ("(a) Public benchmarks", "(b) River gauges")):
        x = g.loc[dom].reindex(ORDER)
        ax.hlines(ypos, x.exact, 1, color=GRID, lw=2.2, zorder=1)
        ax.scatter(x.vin, ypos, marker="s", s=11, color=ORANGE, label="Per-forecast", zorder=3)
        ax.scatter(x.w1, ypos, marker="^", s=14, color=BLUE, label="Transport (W1)", zorder=3)
        ax.scatter(x.exact, ypos, marker="o", s=14, color=AQUA, label="Exact", zorder=4)
        ax.axvline(1, color=INK2, lw=.6)
        ax.set_title(title, color=INK)
        ax.set_xlim(lo, 1.015)
        ax.set_xticks(np.arange(lo, 1.0001, .05)[::-1][::2][::-1] if lo < .8 else np.arange(lo, 1.0001, .05))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([PNAMES[p] for p in ORDER])
    axes[0].set_ylim(-.7, len(ORDER) - .3)
    fig.supxlabel("Reserve relative to separate reservation", fontsize=8, y=.0)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(.58, .965), ncol=3, handletextpad=.3, columnspacing=1.)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return g


def stride_plot(csv, out):
    d = pd.read_csv(csv)
    d = d[(d.group == "ETTh") & np.isclose(d.alpha, .02)]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.65), gridspec_kw=dict(wspace=.42))
    panels = (("myopic", "(a) Myopic violations (%)"), ("t240", "(b) Extra multiplier of CERT (pp)"))
    for ax, (col, title) in zip(axes, panels):
        for delay, c, mk, ls in ((0, BLUE, "o", "-"), (24, ORANGE, "s", "--")):
            x = d[d.delay == delay].sort_values("stride")
            ax.plot(x.stride, x[col], color=c, marker=mk, ms=3.2, lw=1., ls=ls,
                    label="No delay" if delay == 0 else "Delay 24")
        ax.axhline(0, color=INK2, lw=.6)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 12, 24])
        ax.set_xticklabels(["1", "2", "4", "8", "12", "24"])
        ax.minorticks_off()
        ax.set_xlabel("Issue stride")
        ax.set_title(title, color=INK, fontsize=7.5)
    axes[0].set_ylim(-3, 62)
    axes[1].set_ylim(-.3, 7)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(.5, .98), ncol=2, handlelength=2.2)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="river/new29_01183500.npz")
    ap.add_argument("--proposal", default="ft_full")
    ap.add_argument("--days", type=float, default=150.)
    ap.add_argument("--alpha", type=float, default=.02)
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    concept(FIG / "concept.pdf")
    gap = RESULTS / "certified_reserve_gap_s4.csv"
    if gap.exists():
        print(reserve_gap(gap, FIG / "reserve_gap.pdf").round(3).to_string())
    st = RESULTS / "certified_analysis_s4" / "stride.csv"
    if st.exists():
        stride_plot(st, FIG / "stride.pdf")
    if args.site:
        path = RESULTS / "certified_proposals_s4" / args.site
        print(trajectory(path, args.proposal, args.alpha, FIG / "trajectory.pdf", args.days))


if __name__ == "__main__":
    main()
