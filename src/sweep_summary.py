import numpy as np
import pandas as pd

from paths import PAPER, RESULTS
from series import constant_series
from texnum import macro, num

ALPHAS = (0.01, 0.02, 0.05, 0.1)
NAMES = {0.01: "One", 0.02: "Two", 0.05: "Five", 0.1: "Ten"}


def main():
    d = pd.read_csv(RESULTS / "certified_sweep_s4.csv")
    const = constant_series()
    d["gain"] = 100 * (d.frozen - d.pinball) / d.frozen
    d.loc[d.site.isin(const), "gain"] = np.nan
    ex = d[d.controller == "exact"]
    sep = d[d.controller == "separate"].set_index(["site", "proposal", "alpha", "delay"])
    assert (ex.breaches == 0).all() and (d[d.controller == "separate"].breaches == 0).all()
    rows = []
    for delay in (0, 24):
        for a in ALPHAS:
            x = ex[(ex.delay == delay) & np.isclose(ex.alpha, a)].set_index(["site", "proposal", "alpha", "delay"])
            dv = 100 * (x.volume - sep.loc[x.index, "volume"])
            g = x.gain.dropna()
            rows.append(dict(delay=delay, alpha=a, pairs=len(x), bind=100 * x.bind.mean(), lam=x.lam.mean(),
                             volume=100 * x.volume.mean(), mean=g.mean(), median=g.median(), worst=g.min(),
                             dvol=dv.mean(), dvol95=dv.quantile(.95)))
    r = pd.DataFrame(rows)
    print(r.round(3).to_string())
    lines = [r"\begin{tabular}{r r rrr rrr rr}", r"\toprule",
             r" & & \multicolumn{3}{c}{Movement} & \multicolumn{3}{c}{Gain (\%)} & \multicolumn{2}{c}{Exact $-$ separate (pp)}\\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
             r"Delay & $\alpha$ & Binding (\%) & Mean $\lambda_k$ & Retained (\%) & Mean & Median & Worst & Mean & 95\%\\",
             r"\midrule"]
    for k, x in r.iterrows():
        if k == 4:
            lines.append(r"\midrule")
        lines.append(" & ".join([f"{int(x.delay)}", f"{x.alpha:g}", num(x.bind), num(x.lam, 2), num(x.volume), num(x["mean"]),
                                 num(x["median"]), num(x.worst), num(x.dvol), num(x.dvol95)]) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables" / "supp_sweep.tex").write_text("\n".join(lines) + "\n")
    out = []
    for _, x in r.iterrows():
        k = NAMES[x.alpha] + ("Delay" if x.delay else "")
        out += [macro(f"numSweepBind{k}", f"{x.bind:.0f}"), macro(f"numSweepGain{k}", f"{x['mean']:.1f}"),
                macro(f"numSweepWorst{k}", f"{-x.worst:.1f}"), macro(f"numSweepVol{k}", f"{x.volume:.0f}")]
    (PAPER / "numbers_sweep.tex").write_text("\n".join(out) + "\n")
    print("wrote", PAPER / "tables" / "supp_sweep.tex", PAPER / "numbers_sweep.tex")


if __name__ == "__main__":
    main()
