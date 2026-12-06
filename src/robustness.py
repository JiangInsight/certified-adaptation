import glob
from pathlib import Path

import numpy as np
import pandas as pd

from paths import PAPER, RESULTS
from texnum import macro, num
from series import constant_series
A = RESULTS / "certified_analysis_s4"
CONTROLLERS = ("full", "clip0.5", "ogd", "abprod", "myopic", "realized", "separate", "exact", "exact_ogd")
ADAPT = ("route_constant_adagrad", "route_discrepancy_adagrad", "flat", "target", "joint", "local",
         "covariate", "covariate_online", "target_raw", "joint_raw", "local_raw",
         "route_constant_sgd", "route_joint_sgd")
STUDIES = {
    "main": ("certified_eval_s4_realized_cache", ADAPT),
    "self_scale": ("certified_eval_s4_cache", ADAPT),
    "h96": ("certified_eval_h96_s16_realized_cache", ADAPT),
    "bolt": ("certified_eval_bolt_s4_realized_cache", ADAPT),
    "moirai": ("certified_eval_moirai_s4_realized_cache", ADAPT),
    "ft_full": ("certified_eval_s4_realized_cache", ("ft_full",)),
    "ft_lora": ("certified_eval_s4_realized_cache", ("ft_lora",)),
    "bolt_upgrade": ("certified_eval_bolt_s4_realized_cache", ("upgrade",)),
    "moirai_switch": ("certified_eval_moirai_s4_realized_cache", ("upgrade",)),
    "ft_full_self": ("certified_eval_s4_cache", ("ft_full",)),
    "ft_lora_self": ("certified_eval_s4_cache", ("ft_lora",)),
    "interval": ("certified_eval_s4_realized_interval_cache", ADAPT),
    "crps": ("certified_eval_s4_realized_crps_cache", ADAPT),
    "elf": ("certified_eval_s4_realized_elf_cache", ("elf",)),
}
BLOCKS = (
    (r"Thirteen adaptation proposals", (
        (r"Chronos-2 reference, $H=24$ (main)", "main"),
        (r"\quad self-assessed budget scale", "self_scale"),
        (r"\quad interval score, 80\%", "interval"),
        (r"\quad ensemble CRPS", "crps"),
        (r"Chronos-2 reference, $H=96$", "h96"),
        (r"Chronos-Bolt reference", "bolt"),
        (r"Moirai-2 reference", "moirai"))),
    (r"External adaptation, fine-tuning and model replacement", (
        (r"ELF online adaptation~\cite{lee2025lightweight}", "elf"),
        (r"Fine-tuned Chronos-2 (full)", "ft_full"),
        (r"Fine-tuned Chronos-2 (LoRA)", "ft_lora"),
        (r"Upgrade Chronos-Bolt $\to$ Chronos-2", "bolt_upgrade"),
        (r"Switch Moirai-2 $\to$ Chronos-2", "moirai_switch"))),
)
MACRO = {"main": "Main", "self_scale": "Self", "h96": "Long", "bolt": "Bolt", "moirai": "Moirai",
         "ft_full": "FtFull", "ft_lora": "FtLora", "bolt_upgrade": "Upgrade", "moirai_switch": "Switch",
         "interval": "Interval", "crps": "Crps", "elf": "Elf"}


def load_cache(folder):
    files = glob.glob(str(RESULTS / folder / "*.csv"))
    if not files:
        return None
    d = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    d["domain"] = np.where(d.dataset == "river", "river", "public")
    d["gain"] = 100 * (d.frozen - d.pinball) / d.frozen
    const = constant_series()
    d.loc[d.site.isin(const), "gain"] = np.nan
    d["breached"] = d.breaches > 0
    return d


def summary(d, alpha, proposals):
    x = d[(d.clock == "label") & (d.delay == 0) & np.isclose(d.alpha, alpha) & d.proposal.isin(proposals)]
    rows = []
    for c in CONTROLLERS:
        for dom in ("public", "river", "all"):
            y = x[(x.controller == c) & ((x.domain == dom) | (dom == "all"))]
            if y.empty:
                continue
            g = y.gain.dropna()
            rows.append(dict(controller=c, domain=dom, pairs=len(y), series=y.site.nunique(),
                             viol=100 * y.breached.mean(), mean=g.mean(), median=g.median(),
                             p05=g.quantile(.05), worst=g.min(), harm=100 * (g < 0).mean()))
    return pd.DataFrame(rows)


def fmt(x):
    if not np.isfinite(x):
        return "--"
    if abs(x) >= 1e3:
        return num(x, 0)
    return num(x)


def write_table(r, alpha, path):
    r = r[np.isclose(r.alpha, alpha) & (r.domain == "all")].set_index(["study", "controller"])
    lines = [r"\begin{tabular}{l r rrr rrrr rrr}", r"\toprule",
             r" & & \multicolumn{3}{c}{Violated pairs (\%)} & \multicolumn{4}{c}{Mean gain (\%)} & \multicolumn{3}{c}{Worst gain (\%)}\\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-9}\cmidrule(lr){10-12}",
             r"Setting & Pairs & Unc. & OGD & Myopic & Unc. & OGD & \textsc{Cert} & \textsc{Cert}$\circ$OGD & Unc. & OGD & \textsc{Cert}\\"]
    for title, rows in BLOCKS:
        lines += [r"\midrule", r"\multicolumn{12}{l}{\emph{" + title + r"}}\\"]
        for label, study in rows:
            if (study, "exact") not in r.index:
                continue
            g = lambda c, k: r.loc[(study, c), k]
            for c in ("exact", "exact_ogd", "separate"):
                assert g(c, "viol") == 0, (study, c)
            lines.append(" & ".join([label, f"{int(g('full', 'pairs'))}", f"{g('full', 'viol'):.0f}",
                                     f"{g('ogd', 'viol'):.0f}", f"{g('myopic', 'viol'):.0f}", fmt(g('full', 'mean')),
                                     fmt(g('ogd', 'mean')), fmt(g('exact', 'mean')), fmt(g('exact_ogd', 'mean')),
                                     fmt(g('full', 'worst')), fmt(g('ogd', 'worst')), fmt(g('exact', 'worst'))]) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(path).write_text("\n".join(lines) + "\n")
    print("wrote", path)


def write_macros(r, alpha, path):
    r = r[np.isclose(r.alpha, alpha) & (r.domain == "all")].set_index(["study", "controller"])
    out = []

    def m(name, v):
        out.append(macro(name, v))
    uncert = ("full", "clip0.5", "ogd", "myopic", "realized")
    for study, k in MACRO.items():
        if (study, "exact") not in r.index:
            continue
        g = lambda c, f: r.loc[(study, c), f]
        m(f"numRob{k}UncMean", f"{g('full', 'mean'):.1f}")
        m(f"numRob{k}UncMed", f"{g('full', 'median'):.1f}")
        m(f"numRob{k}UncWorst", f"{-g('full', 'worst'):.0f}")
        m(f"numRob{k}UncHarm", f"{g('full', 'harm'):.0f}")
        m(f"numRob{k}ViolUnc", f"{g('full', 'viol'):.0f}")
        m(f"numRob{k}ViolOgd", f"{g('ogd', 'viol'):.0f}")
        m(f"numRob{k}ViolMyo", f"{g('myopic', 'viol'):.0f}")
        m(f"numRob{k}ViolReal", f"{g('realized', 'viol'):.0f}")
        m(f"numRob{k}ViolLo", f"{min(g(c, 'viol') for c in uncert):.0f}")
        m(f"numRob{k}ViolHi", f"{max(g(c, 'viol') for c in uncert):.0f}")
        m(f"numRob{k}Ogd", f"{g('ogd', 'mean'):.1f}")
        m(f"numRob{k}OgdWorst", f"{-g('ogd', 'worst'):.0f}")
        m(f"numRob{k}Cert", f"{g('exact', 'mean'):.1f}")
        m(f"numRob{k}CertMed", f"{g('exact', 'median'):.1f}")
        m(f"numRob{k}CertWorst", f"{-g('exact', 'worst'):.1f}")
        m(f"numRob{k}CertOgd", f"{g('exact_ogd', 'mean'):.1f}")
        m(f"numRob{k}CertOgdWorst", f"{-g('exact_ogd', 'worst'):.1f}")
        m(f"numRob{k}Series", f"{int(g('full', 'series'))}")
    vmax = max(r.loc[(s, c), "viol"] for s in MACRO for c in uncert if (s, c) in r.index)
    m("numRobViolMax", f"{vmax:.0f}")
    shown = [r.loc[(s, c), "viol"] for s in MACRO for c in ("full", "ogd", "myopic") if (s, c) in r.index]
    m("numRobTabViolLo", f"{min(shown):.0f}")
    m("numRobTabViolHi", f"{max(shown):.0f}")
    m("numRobUncWorstMax", f"{max(-r.loc[(s, 'full'), 'worst'] for s in MACRO if (s, 'full') in r.index):.0f}")
    cw = [-r.loc[(s, "exact"), "worst"] for s in MACRO if s != "self_scale" and (s, "exact") in r.index]
    m("numRobCertWorstLo", f"{min(cw):.1f}")
    m("numRobCertWorstHi", f"{max(cw):.1f}")
    e = load_cache(STUDIES["elf"][0])
    if e is not None and ("elf", "abprod") in r.index:
        f = e[(e.controller == "full") & np.isclose(e.alpha, alpha)]
        m("numRobElfAbprod", f"{r.loc[('elf', 'abprod'), 'mean']:.1f}")
        m("numRobElfEttmOne", f"{f[f.dataset == 'ETTm1'].gain.mean():.1f}")
        m("numRobElfSolarHarm", f"{int((f[f.dataset == 'Solar-Energy'].gain < 0).sum())}")
        m("numRobElfRiverHarm", f"{int((f[f.dataset == 'river'].gain < 0).sum())}")
    Path(path).write_text("\n".join(out) + "\n")
    print("wrote", path, len(out) - 1, "macros")


def main():
    out = []
    for study, (folder, props) in STUDIES.items():
        d = load_cache(folder)
        if d is None or not d.proposal.isin(props).any():
            print("missing", study)
            continue
        for alpha in (0.02, 0.05):
            s = summary(d, alpha, props)
            if s.empty:
                continue
            s.insert(0, "alpha", alpha)
            s.insert(0, "study", study)
            out.append(s)
            v = s[s.domain == "all"].set_index("controller")
            print(f"\n{study} alpha={alpha} series={int(v.series.max())}")
            print(v[["pairs", "viol", "mean", "median", "p05", "worst"]].round(2).to_string())
    r = pd.concat(out)
    A.mkdir(parents=True, exist_ok=True)
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    r.to_csv(A / "robustness.csv", index=False)
    write_table(r, 0.02, PAPER / "tables" / "robustness.tex")
    write_macros(r, 0.02, PAPER / "numbers_robust.tex")


if __name__ == "__main__":
    main()
