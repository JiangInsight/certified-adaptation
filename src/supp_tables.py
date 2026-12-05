import numpy as np
import pandas as pd

from paths import PAPER, RESULTS
A = RESULTS / "certified_analysis_s4"
T = PAPER / "tables"
NAMES = {"full": "Unconstrained", "clip0.5": r"Constant $\lambda=0.5$", "ogd": r"OGD on $\lambda$",
         "abprod": "(A,B)-Prod", "myopic": "Myopic budget", "realized": "Realized budget",
         "separate": "Separate", "vintage": "Per-forecast", "exact": r"\textsc{Cert}",
         "exact_ogd": r"\textsc{Cert}$\circ$OGD"}


def write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def viol_by_alpha():
    br = pd.read_csv(A / "breach_by_alpha.csv").set_index(["domain", "controller"])
    alphas = ["0.01", "0.02", "0.05", "0.1"]
    lines = [r"\begin{tabular}{l rrrr rrrr}", r"\toprule",
             r" & \multicolumn{4}{c}{Public} & \multicolumn{4}{c}{River}\\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             "Controller & " + " & ".join([f"${a}$" for a in alphas] * 2) + r"\\", r"\midrule"]
    for c in ("full", "clip0.5", "ogd", "abprod", "myopic", "realized", "separate", "vintage", "exact", "exact_ogd"):
        if c == "separate":
            lines.append(r"\midrule")
        lines.append(" & ".join([NAMES[c]] + [f"{br.loc[(dom, c), a]:.1f}" for dom in ("public", "river")
                                              for a in alphas]) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(T / "supp_viol_alpha.tex", lines)


def clocks():
    g = pd.read_csv(A / "gap.csv")
    b = pd.read_csv(A / "breach_by_clock.csv")
    name = {("label", 0): "Label, no delay", ("label", 24): "Label, delay 24", ("window", 0): "Window"}
    lines = [r"\begin{tabular}{ll rrr rr}", r"\toprule",
             r"Schedule & $\alpha$ & Myopic viol. & Realized viol. & \textsc{Cert} viol. & $\Delta$ movement & $\Delta$ movement (p95)\\",
             r"\midrule"]
    for _, r in g.iterrows():
        k = (r.clock, int(r.delay))
        if r.alpha not in (0.02, 0.05):
            continue
        bb = b[(b.clock == r.clock) & (b.delay == r.delay) & (np.isclose(b.alpha, r.alpha))].iloc[0]
        lines.append(" & ".join([name[k], f"{r.alpha:g}", f"{bb.myopic:.1f}", f"{bb.realized:.1f}",
                                 f"{bb.exact:.1f}", f"{r.dvol:.2f}", f"{r.dvol_p95:.2f}"]) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(T / "supp_clocks.tex", lines)


def stride():
    s = pd.read_csv(A / "stride.csv")
    if "group" not in s:
        s["group"] = "ETTh"
    order = {"ETTh": 0, "ETTm1": 1, "Weather": 2, "river": 3}
    label = {"ETTh": "ETTh1/2", "ETTm1": "ETTm1", "Weather": "Weather", "river": "River"}
    s = s[np.isclose(s.alpha, .02)].assign(o=lambda t: t.group.map(order)).sort_values(["o", "delay", "stride"])
    lines = [r"\begin{tabular}{lrr rrr rr}", r"\toprule",
             r"Data & Delay & Stride & First 10 days & First 30 days & Whole period & Myopic viol. & Realized viol.\\",
             r"\midrule"]
    prev = None
    for _, r in s.iterrows():
        if prev is not None and r.group != prev:
            lines.append(r"\midrule")
        prev = r.group
        lines.append(" & ".join([label[r.group], f"{int(r.delay)}", f"{int(r.stride)}", f"{r.t240:.2f}", f"{r.t720:.2f}",
                                 f"{r['all']:.2f}", f"{r.myopic:.1f}", f"{r.realized:.1f}"]) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(T / "supp_stride.tex", lines)


def timing():
    f = A / "timing.csv"
    if not f.exists():
        return
    t = pd.read_csv(f)
    p = t.pivot_table(index=["stride", "series", "n", "delay"], columns="mode", values="ms_per_issue").reset_index()
    lines = [r"\begin{tabular}{llrr rrrr}", r"\toprule",
             r"Stride & Series & Issues & Delay & Separate & Per-forecast & W1 & \textsc{Cert}\\", r"\midrule"]
    def label(s):
        head, _, tail = s.rpartition("_")
        return f"River {tail}" if head in ("holdout", "new29") else head

    for _, r in p.iterrows():
        lines.append(" & ".join([r.stride.replace("s", ""), label(r.series), f"{int(r.n)}",
                                 f"{int(r.delay)}", f"{r.separate:.3f}", f"{r.vintage:.3f}", f"{r.w1:.3f}",
                                 f"{r.exact:.3f}"]) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(T / "supp_timing.tex", lines)


if __name__ == "__main__":
    viol_by_alpha()
    clocks()
    stride()
    timing()
    print(sorted(p.name for p in T.glob("supp_*.tex")))
