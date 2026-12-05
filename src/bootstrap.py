import argparse

import numpy as np
import pandas as pd

from paths import PAPER
from robustness import A, ADAPT, load_cache

B, SEED = 2000, 0


def table(d, proposals, alpha=0.02):
    x = d[(d.clock == "label") & (d.delay == 0) & np.isclose(d.alpha, alpha) & d.proposal.isin(proposals)]
    v = x.pivot_table(index=["domain", "site", "proposal"], columns="controller", values="breached")
    g = x.pivot_table(index=["domain", "site", "proposal"], columns="controller", values="gain")
    return g.reindex(index=v.index, columns=v.columns), v


def boot(g, v, rng):
    out = []
    for dom in ("public", "river"):
        gd, vd = g.loc[dom], v.loc[dom]
        sites = gd.index.get_level_values("site").unique()
        groups = {s: i for i, s in enumerate(sites)}
        code = np.array([groups[s] for s in gd.index.get_level_values("site")])
        G, V = gd.to_numpy(float), vd.to_numpy(float)
        cols = list(gd.columns)
        stats = []
        for b in range(B + 1):
            w = np.bincount(rng.integers(0, len(sites), len(sites)), minlength=len(sites)) if b else np.ones(len(sites))
            wt = w[code].astype(float)
            ok = np.isfinite(G)
            mean = np.nansum(G * wt[:, None], 0) / np.sum(ok * wt[:, None], 0)
            viol = np.sum(V * wt[:, None], 0) / wt.sum() * 100
            stats.append(np.concatenate((mean, viol)))
        S = np.array(stats)
        names = [f"mean:{c}" for c in cols] + [f"viol:{c}" for c in cols]
        df = pd.DataFrame(S, columns=names)
        c = cols.index
        if {"exact_ogd", "ogd", "exact", "separate", "full"} <= set(cols):
            df["diff:exact_ogd-ogd"] = df["mean:exact_ogd"] - df["mean:ogd"]
            df["diff:exact-separate"] = df["mean:exact"] - df["mean:separate"]
            df["diff:exact-full"] = df["mean:exact"] - df["mean:full"]
            df["ratio:exact_ogd/ogd"] = 100 * df["mean:exact_ogd"] / df["mean:ogd"]
        est = df.iloc[0]
        lo, hi = df.iloc[1:].quantile(.025), df.iloc[1:].quantile(.975)
        out.append(pd.DataFrame(dict(domain=dom, stat=df.columns, estimate=est.values, lo=lo.values, hi=hi.values)))
        del c
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="certified_eval_s4_realized_cache")
    ap.add_argument("--proposals", choices=("adapt", "finetune"), default="adapt")
    args = ap.parse_args()
    d = load_cache(args.cache)
    props = ADAPT if args.proposals == "adapt" else ("ft_full", "ft_lora")
    g, v = table(d, props)
    r = boot(g, v, np.random.default_rng(SEED))
    name = f"bootstrap_{args.cache.replace('certified_eval_', '').replace('_cache', '')}_{args.proposals}.csv"
    A.mkdir(parents=True, exist_ok=True)
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    r.to_csv(A / name, index=False)
    pd.set_option("display.width", 160)
    print(r.round(2).to_string(index=False))
    if args.proposals == "adapt" and args.cache == "certified_eval_s4_realized_cache":
        write_latex(r, PAPER / "tables" / "supp_bootstrap.tex")


LATEX_ROWS = (
    ("viol:full", r"Violated pairs (\%): unconstrained"),
    ("viol:ogd", r"Violated pairs (\%): OGD"),
    ("viol:myopic", r"Violated pairs (\%): myopic budget"),
    ("viol:realized", r"Violated pairs (\%): realized budget"),
    ("mean:ogd", r"Mean gain (\%): OGD"),
    ("mean:exact", r"Mean gain (\%): \textsc{Cert}"),
    ("mean:exact_ogd", r"Mean gain (\%): \textsc{Cert}$\circ$OGD"),
    ("diff:exact-full", r"\textsc{Cert} $-$ unconstrained (pp)"),
    ("diff:exact_ogd-ogd", r"\textsc{Cert}$\circ$OGD $-$ OGD (pp)"),
    ("diff:exact-separate", r"\textsc{Cert} $-$ separate (pp)"),
    ("ratio:exact_ogd/ogd", r"\textsc{Cert}$\circ$OGD / OGD (\%)"),
)


def _num(x, nd):
    s = f"{x:.{nd}f}"
    return f"{0:.{nd}f}" if float(s) == 0 else s


def write_latex(r, path):
    t = r.set_index(["domain", "stat"])
    lines = [r"\begin{tabular}{l rr rr}", r"\toprule",
             r" & \multicolumn{2}{c}{Public} & \multicolumn{2}{c}{River}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Statistic & Estimate & 95\% interval & Estimate & 95\% interval\\", r"\midrule"]
    for key, label in LATEX_ROWS:
        cells = [label]
        for dom in ("public", "river"):
            e = t.loc[(dom, key)]
            nd = 2 if key.startswith("diff:exact-sep") else 1
            cells += [_num(e.estimate, nd), f"[{_num(e.lo, nd)}, {_num(e.hi, nd)}]"]
        lines.append(" & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
