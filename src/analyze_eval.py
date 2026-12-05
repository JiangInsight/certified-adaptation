import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paths import PAPER, RESULTS
from series import constant_series
NAMES = {"full": "Unconstrained", "clip0.5": r"Constant $\lambda=0.5$", "ogd": "OGD on $\\lambda$",
         "abprod": "(A,B)-Prod", "myopic": "Myopic budget", "realized": "Realized budget",
         "separate": "Separate", "vintage": "Per-forecast", "w1": "Transport (W1)",
         "exact": r"\textsc{Cert}", "exact_ogd": r"\textsc{Cert}$\circ$OGD"}
UNSAFE = ("full", "clip0.5", "ogd", "abprod", "myopic", "realized")
SAFE = ("separate", "vintage", "w1", "exact", "exact_ogd")
PNAMES = {"target": "Target", "joint": "Joint", "local": "Local", "target_raw": "Target (raw)",
          "joint_raw": "Joint (raw)", "local_raw": "Local (raw)", "covariate": "Covariate",
          "covariate_online": "Covariate-online", "route_constant_adagrad": "Route-const-AG",
          "route_discrepancy_adagrad": "Route-disc-AG", "route_constant_sgd": "Route-const-SGD",
          "route_joint_sgd": "Route-joint-SGD", "flat": "Flat ensemble"}
ORDER = list(PNAMES)
MAIN_TAG = "_realized"
VIOL_PROFILE = RESULTS / "certified_violation_profile_s4_realized.csv"


def load(stride, tag=MAIN_TAG):
    files = glob.glob(str(RESULTS / f"certified_eval_s{stride}{tag}_cache" / "*.csv"))
    d = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    d["domain"] = np.where(d.dataset == "river", "river", "public")
    d["gain"] = 100 * (d.frozen - d.pinball) / d.frozen
    const = constant_series()
    d.loc[d.site.isin(const), "gain"] = np.nan
    d["breached"] = d.breaches > 0
    return d


def fmt(x, nd=1):
    if not np.isfinite(x):
        return "--"
    if round(x, nd) == 0:
        x = 0.
    if abs(x) >= 1e4:
        e = int(np.floor(np.log10(abs(x))))
        return f"${'-' if x < 0 else ''}{abs(x) / 10 ** e:.1f}\\!\\times\\!10^{{{e}}}$"
    return f"{x:.{nd}f}"


def main_table(d, alpha):
    x = d[(d.clock == "label") & (d.delay == 0) & (d.alpha == alpha)]
    rows = []
    for c in UNSAFE + SAFE:
        r = {"controller": c}
        for dom in ("public", "river"):
            y = x[(x.controller == c) & (x.domain == dom)]
            if y.empty:
                continue
            r[dom + "_mean"] = y.gain.mean()
            r[dom + "_median"] = y.gain.median()
            r[dom + "_p05"] = y.gain.quantile(.05)
            r[dom + "_breach"] = 100 * y.breached.mean()
            r[dom + "_over"] = y.overshoot.max()
            r[dom + "_volume"] = y.volume.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def write_main(t, alpha, path):
    lines = [r"\begin{tabular}{l rrrr rrrr}", r"\toprule",
             r" & \multicolumn{4}{c}{Public} & \multicolumn{4}{c}{River}\\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"Controller & Mean & Median & 5\% & Viol.\,\% & Mean & Median & 5\% & Viol.\,\%\\", r"\midrule"]
    for k, r in t.iterrows():
        if r.controller == "separate":
            lines.append(r"\midrule")
        cells = [NAMES[r.controller]]
        for dom in ("public", "river"):
            cells += [fmt(r.get(dom + "_mean", np.nan)), fmt(r.get(dom + "_median", np.nan)),
                      fmt(r.get(dom + "_p05", np.nan)), fmt(r.get(dom + "_breach", np.nan))]
        lines.append(" & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def proposal_table(d, alpha, path):
    x = d[(d.clock == "label") & (d.delay == 0) & (d.alpha == alpha)]
    lines = [r"\begin{tabular}{l rrrr rrrr}", r"\toprule",
             r" & \multicolumn{4}{c}{Public: median gain (\%)} & \multicolumn{4}{c}{River: median gain (\%)}\\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"Proposal & Unc. & OGD & \textsc{Cert} & \textsc{Cert}$\circ$OGD & Unc. & OGD & \textsc{Cert} & \textsc{Cert}$\circ$OGD\\",
             r"\midrule"]
    out = []
    for p in ORDER:
        cells = [PNAMES[p]]
        for dom in ("public", "river"):
            for c in ("full", "ogd", "exact", "exact_ogd"):
                y = x[(x.proposal == p) & (x.domain == dom) & (x.controller == c)]
                v = y.gain.median() if len(y) else np.nan
                cells.append(fmt(v))
                out.append(dict(proposal=p, domain=dom, controller=c, median=v, mean=y.gain.mean(),
                                p05=y.gain.quantile(.05) if len(y) else np.nan,
                                breach=100 * y.breached.mean() if len(y) else np.nan))
        lines.append(" & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")
    return pd.DataFrame(out)


def gap_table(d):
    rows = []
    for (clock, delay), x in d.groupby(["clock", "delay"]):
        for alpha, y in x.groupby("alpha"):
            v = y.pivot_table(index=["site", "proposal"], columns="controller", values="volume")
            g = y.pivot_table(index=["site", "proposal"], columns="controller", values="gain")
            if not {"exact", "separate"} <= set(v.columns):
                continue
            r = dict(clock=clock, delay=delay, alpha=alpha,
                     vol_exact=v.exact.mean(), vol_sep=v.separate.mean(),
                     vol_vin=v.vintage.mean() if "vintage" in v else np.nan,
                     dvol=100 * (v.exact - v.separate).mean(),
                     dvol_p95=100 * (v.exact - v.separate).quantile(.95),
                     share_more=100 * ((v.exact - v.separate) > 1e-6).mean(),
                     share_less=100 * ((v.exact - v.separate) < -1e-6).mean(),
                     dgain=(g.exact - g.separate).mean(), dgain_med=(g.exact - g.separate).median())
            rows.append(r)
    return pd.DataFrame(rows)


STRIDE_GROUPS = {"ETTh": ("ETTh1", "ETTh2"), "ETTm1": ("ETTm1",), "Weather": ("Weather",), "river": ("river",)}


def stride_study(strides=(1, 2, 4, 8, 12, 24), scale=MAIN_TAG):
    rows = []
    for st in strides:
        tag = ("_lite" if st == 4 else "") + scale
        files = glob.glob(str(RESULTS / f"certified_eval_s{st}{tag}_cache" / "*.csv"))
        if not files:
            continue
        dd = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
        for group, names in STRIDE_GROUPS.items():
            d = dd[dd.dataset.isin(names)]
            if d.empty:
                continue
            rows += _stride_rows(d, st, group)
    return pd.DataFrame(rows)


def _stride_rows(d, st, group):
    rows = []
    if True:
        for (delay, alpha), x in d.groupby(["delay", "alpha"]):
            cols = ["volume", "lam_first"] + [c for c in ("lam_t240", "lam_t720") if c in x]
            v = x.pivot_table(index=["site", "proposal"], columns="controller", values=cols)
            b = x.groupby("controller").breaches.apply(lambda u: 100 * (u > 0).mean())
            g = x.pivot_table(index=["site", "proposal"], columns="controller", values="pinball")
            rows.append(dict(group=group, stride=st, delay=delay, alpha=alpha, series=x.site.nunique(),
                             first=100 * (v["lam_first"].exact - v["lam_first"].separate).mean(),
                             all=100 * (v["volume"].exact - v["volume"].separate).mean(),
                             first_vin=100 * (v["lam_first"].vintage - v["lam_first"].separate).mean(),
                             t240=100 * (v["lam_t240"].exact - v["lam_t240"].separate).mean() if "lam_t240" in x else np.nan,
                             t720=100 * (v["lam_t720"].exact - v["lam_t720"].separate).mean() if "lam_t720" in x else np.nan,
                             t240_vin=100 * (v["lam_t240"].vintage - v["lam_t240"].separate).mean() if "lam_t240" in x else np.nan,
                             loss_ratio=float((g.exact / g.separate).mean()),
                             myopic=b.get("myopic", np.nan), realized=b.get("realized", np.nan),
                             exact_viol=b.get("exact", np.nan)))
    return rows


def write_violations(br, path, alpha=0.02):
    vp = VIOL_PROFILE
    if not vp.exists():
        return
    v = pd.read_csv(vp)
    v["domain"] = np.where(v.dataset == "river", "river", "public")
    v = v[(v.alpha == alpha) & v.proposal.isin(ORDER)]
    g = v.groupby(["controller", "domain"])[["any", "late", "final"]].mean().mul(100)
    lines = [r"\begin{tabular}{l rrr rrr}", r"\toprule",
             r" & \multicolumn{3}{c}{Public} & \multicolumn{3}{c}{River}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Controller & Any & Late & End & Any & Late & End\\", r"\midrule"]
    for c in UNSAFE:
        cells = [NAMES[c]] + [f"{g.loc[(c, dom), k]:.1f}" for dom in ("public", "river") for k in ("any", "late", "final")]
        lines.append(" & ".join(cells) + r"\\")
    lines.append(r"\midrule")
    safe = [c for c in SAFE if c != "w1"]
    worst = {dom: max(br.loc[(dom, c), alpha] for c in safe) for dom in ("public", "river")}
    cells = [r"All certified"] + [f"{worst[dom]:.1f}" for dom in ("public", "river") for _ in range(3)]
    lines += [" & ".join(cells) + r"\\", r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--stride-study", action="store_true")
    ap.add_argument("--stride-scale", default=MAIN_TAG, help='cache suffix of the lite runs ("" = self-assessed)')
    args = ap.parse_args()
    if args.stride_study:
        t = stride_study(scale=args.stride_scale)
        if t.empty:
            raise SystemExit("no stride caches for scale " + repr(args.stride_scale))
        out = RESULTS / "certified_analysis_s4"
        out.mkdir(exist_ok=True)
        t.to_csv(out / "stride.csv", index=False)
        print(t.round(3).to_string())
        return
    d_all = load(args.stride)
    d = d_all[d_all.proposal.isin(ORDER)].copy()
    out = RESULTS / f"certified_analysis_s{args.stride}"
    out.mkdir(exist_ok=True)
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    print("series", d.site.nunique(), d.groupby("domain").site.nunique().to_dict())
    for alpha in (0.01, 0.02, 0.05, 0.1):
        t = main_table(d, alpha)
        t.to_csv(out / f"main_alpha{alpha}.csv", index=False)
        write_main(t, alpha, PAPER / "tables" / f"main_alpha{alpha:g}.tex")
        if alpha == args.alpha:
            print(t.round(2).to_string())
    pt = proposal_table(d, args.alpha, PAPER / "tables" / "proposals.tex")
    pt.to_csv(out / "proposals.csv", index=False)
    gt = gap_table(d)
    gt.to_csv(out / "gap.csv", index=False)
    print(gt.round(3).to_string())
    x = d[(d.clock == "label") & (d.delay == 0)]
    br = x.groupby(["domain", "controller", "alpha"]).breached.mean().mul(100).unstack("alpha")
    br.to_csv(out / "breach_by_alpha.csv")
    print(br.round(1).to_string())
    write_violations(br, PAPER / "tables" / "violations.tex")
    y = d[d.controller.isin(["myopic", "realized", "separate", "vintage", "exact"])]
    cl = y.groupby(["clock", "delay", "alpha", "controller"]).breached.mean().mul(100).unstack("controller")
    cl.to_csv(out / "breach_by_clock.csv")
    print(cl.round(1).to_string())
    json.dump(dict(series=int(d.site.nunique()), rows=int(len(d))), open(out / "meta.json", "w"))
    extra = finetune_summary(d_all, args.alpha, out) + scale_stats(args.stride) + ft_concentration(args.stride)
    ds = load(args.stride, tag="")
    ds = ds[ds.proposal.isin(ORDER)]
    write_main(main_table(ds, args.alpha), args.alpha, PAPER / "tables" / "supp_main_self.tex")
    write_numbers(d, args.alpha, extra)


def _m(name, value):
    return "\\newcommand{\\" + name + "}{" + str(value) + "}"


DSNAMES = {"ETTh1": "ETTh1", "ETTh2": "ETTh2", "ETTm1": "ETTm1", "ETTm2": "ETTm2", "Electricity": "Electricity",
           "Solar-Energy": "Solar-Energy", "Weather": "Weather", "river": "River gauges"}


def finetune_summary(d_all, alpha, out):
    x = d_all[(d_all.clock == "label") & (d_all.delay == 0) & (d_all.alpha == alpha)
              & d_all.proposal.isin(["ft_full", "ft_lora"])]
    if x.empty:
        return []
    v = x.pivot_table(index=["dataset", "site", "proposal"], columns="controller", values="breached").astype(float)
    g = x.pivot_table(index=["dataset", "site", "proposal"], columns="controller", values="gain")
    g = g.reindex(index=v.index, columns=v.columns)
    rows = []
    for (ds, p), vv in v.groupby(level=["dataset", "proposal"]):
        gg = g.loc[vv.index]
        rows.append(dict(dataset=ds, proposal=p, series=len(vv), unc=gg["full"].mean(), unc_med=gg["full"].median(),
                         harm=100 * (gg["full"].dropna() < 0).mean(), unc_min=gg["full"].min(),
                         viol=100 * vv["full"].mean(), viol_ogd=100 * vv["ogd"].mean(), ogd=gg["ogd"].mean(),
                         cert=gg["exact"].mean(), cert_min=gg["exact"].min(), certogd=gg["exact_ogd"].mean()))
    t = pd.DataFrame(rows)
    t.to_csv(out / "finetune.csv", index=False)
    lines = [r"\begin{tabular}{l r rrrrr rrrrr}", r"\toprule",
             r" & & \multicolumn{5}{c}{Full fine-tuning} & \multicolumn{5}{c}{LoRA}\\",
             r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
             r"Dataset & Series & Unc. & Harm.\,\% & Viol.\,\% & \textsc{Cert} & Worst & Unc. & Harm.\,\% & Viol.\,\% & \textsc{Cert} & Worst\\",
             r"\midrule"]
    for ds in DSNAMES:
        r = t[t.dataset == ds].set_index("proposal")
        if r.empty:
            continue
        cells = [DSNAMES[ds], f"{int(r.series.iloc[0])}"]
        for p in ("ft_full", "ft_lora"):
            q = r.loc[p]
            cells += [fmt(q.unc), f"{q.harm:.0f}", f"{q.viol:.0f}", fmt(q.cert), fmt(q.cert_min)]
        lines.append(" & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables" / "supp_finetune.tex").write_text("\n".join(lines) + "\n")
    m = []
    for p, k in (("ft_full", "Full"), ("ft_lora", "Lora")):
        gp = g.xs(p, level="proposal")
        vp = v.xs(p, level="proposal")
        m += [_m(f"numFtUnc{k}", f"{gp['full'].mean():.1f}"), _m(f"numFtUncMed{k}", f"{gp['full'].median():.1f}"),
              _m(f"numFtHarm{k}", f"{100 * (gp['full'].dropna() < 0).mean():.0f}"),
              _m(f"numFtUncMin{k}", f"{gp['full'].min():.0f}"),
              _m(f"numFtViol{k}", f"{100 * vp['full'].mean():.0f}"), _m(f"numFtViolOgd{k}", f"{100 * vp['ogd'].mean():.0f}"),
              _m(f"numFtViolMyo{k}", f"{100 * vp['myopic'].mean():.0f}"),
              _m(f"numFtOgd{k}", f"{gp['ogd'].mean():.1f}"),
              _m(f"numFtCert{k}", f"{gp['exact'].mean():.1f}"), _m(f"numFtCertMin{k}", f"{-gp['exact'].min():.1f}"),
              _m(f"numFtCertOgd{k}", f"{gp['exact_ogd'].mean():.1f}"),
              _m(f"numFtRetain{k}", f"{100 * gp['exact'].mean() / gp['full'].mean():.0f}")]
    ett = ("ETTh1", "ETTh2", "ETTm1", "ETTm2")
    for p, k in (("ft_full", "Full"), ("ft_lora", "Lora")):
        gp = g.xs(p, level="proposal")
        ds = gp.index.get_level_values("dataset")
        for name, mask in (("Ett", ds.isin(ett)), ("River", ds == "river"), ("Weather", ds == "Weather"),
                           ("Public", ds != "river")):
            sub = gp[mask]
            m.append(_m(f"numFtRetain{name}{k}", f"{100 * sub['exact'].mean() / sub['full'].mean():.0f}"))
    for a, k in ((0.01, "LoAlpha"), (0.1, "HiAlpha")):
        y = d_all[(d_all.clock == "label") & (d_all.delay == 0) & (d_all.alpha == a) & (d_all.proposal == "ft_full")]
        gy = y.pivot_table(index="site", columns="controller", values="gain")
        m.append(_m(f"numFtRetain{k}", f"{100 * gy['exact'].mean() / gy['full'].mean():.0f}"))
    lam = x[x.controller == "exact"].groupby("proposal").lam.mean()
    m += [_m("numFtLamFull", f"{100 * (1 - lam['ft_full']):.0f}"), _m("numFtLamLora", f"{100 * (1 - lam['ft_lora']):.0f}")]
    sol = t[(t.dataset == "Solar-Energy") & (t.proposal == "ft_full")].iloc[0]
    riv = t[(t.dataset == "river") & (t.proposal == "ft_full")].iloc[0]
    m += [_m("numFtSolarCert", fmt(sol.cert)), _m("numFtSolarCertOgd", fmt(sol.certogd)),
          _m("numFtSolarUnc", fmt(sol.unc))]
    m += [_m("numFtSolarHarm", f"{int(round(sol.harm * sol.series / 100))}"), _m("numFtSolarSeries", int(sol.series)),
          _m("numFtSolarMin", f"{-sol.unc_min:.0f}"), _m("numFtRiverMean", f"{riv.unc:.0f}"),
          _m("numFtRiverMin", f"{-riv.unc_min:.0f}"),
          _m("numFtRiverViol", f"{riv.viol:.0f}"), _m("numFtRiverViolOgd", f"{riv.viol_ogd:.0f}"),
          _m("numFtRiverOgd", fmt(riv.ogd)), _m("numFtRiverCert", fmt(riv.cert)),
          _m("numFtBestMean", f"{t[t.proposal == 'ft_full'].unc.max():.0f}")]
    print(t.round(2).to_string())
    return m


def ft_concentration(stride, proposal="ft_full", top=.05):
    from certificate import pinball
    res = {}
    for name, pat in (("River", "river/*.npz"), ("Ett", "ETT*/*.npz")):
        out = []
        for f in sorted(glob.glob(str(RESULTS / f"certified_proposals_s{stride}" / pat))):
            if f.endswith(".tmp.npz"):
                continue
            z = np.load(f)
            if proposal not in z.files:
                continue
            y = z["truth"]
            m = np.isfinite(y)
            yy = np.where(m, y, 0.)
            b, q = z["frozen"], z[proposal]
            imp = ((pinball(b, yy) - pinball(q, yy)) * m).sum(1)
            dep = np.abs(q - b).mean((1, 2))
            if imp.sum() <= 0:
                continue
            out.append(imp[dep >= np.quantile(dep, 1 - top)].sum() / imp.sum())
        res[name] = np.median(out) if out else np.nan
    share, harmful = [], []
    for f in sorted(glob.glob(str(RESULTS / f"certified_proposals_s{stride}" / "Solar-Energy" / "*.npz"))):
        if f.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        y = z["truth"]
        m = np.isfinite(y)
        yy = np.where(m, y, 0.)
        b, q = z["frozen"], z[proposal]
        imp = ((pinball(b, yy) - pinball(q, yy)) * m).sum(1)
        dep = np.abs(q - b).mean((1, 2))
        big = dep >= np.quantile(dep, .9)
        if imp.sum() > 0:
            share.append(imp[big].sum() / imp.sum())
        harmful.append(imp[~big].sum() < 0)
    return [_m("numFtConcRiver", f"{100 * res['River']:.0f}"), _m("numFtConcEtt", f"{100 * res['Ett']:.0f}"),
            _m("numFtConcSolar", f"{100 * np.median(share):.0f}"),
            _m("numFtSolarSmallHarm", f"{int(np.sum(harmful))}")]


def scale_stats(stride):
    import certify_eval as E
    rows = []
    for f in sorted(glob.glob(str(RESULTS / f"certified_proposals_s{stride}" / "*" / "*.npz"))):
        if f.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        b, y, o = z["frozen"], z["truth"], z["t"].astype(np.int64)
        s0 = E.self_score(b)
        s1 = E.realized_scale(b, y, o, s0)
        real = E.score(b, y)
        rows.append(dict(site=Path(f).stem, ratio=real / max(s0.mean(), 1e-300), fallback=np.mean(s1 == s0),
                         ratio_trailing=real / max(s1.mean(), 1e-300)))
    r = pd.DataFrame(rows)
    const = constant_series()
    r = r[~r.site.isin(const)]
    r.to_csv(RESULTS / "certified_analysis_s4" / "scale_stats.csv", index=False)
    q = r.ratio.quantile([.25, .5, .75])
    return [_m("numScaleRatio", f"{q[.5]:.1f}"), _m("numScaleRatioLo", f"{q[.25]:.1f}"),
            _m("numScaleRatioHi", f"{q[.75]:.1f}"), _m("numScaleFallback", f"{100 * r.fallback.median():.1f}"),
            _m("numScaleTrail", f"{r.ratio_trailing.median():.2f}")]


def write_numbers(d, alpha, extra=()):
    x = d[(d.clock == "label") & (d.delay == 0) & (d.alpha == alpha)]
    lines = list(extra)
    n_pub = d[d.domain == "public"].site.nunique()
    n_riv = d[d.domain == "river"].site.nunique()
    lines += [_m("numSeries", n_pub + n_riv), _m("numPublic", n_pub), _m("numRiver", n_riv),
              _m("numDomains", d.dataset.nunique()), _m("numProposals", len(ORDER)),
              _m("numMinTest", int(d.n.min())), _m("numMaxTest", int(d.n.max())), _m("numAlpha", f"{alpha:g}")]
    viol = x.groupby(["controller", "domain"]).breached.mean().mul(100)
    tag = dict(full="Full", ogd="Ogd", myopic="Myo", realized="Real", abprod="AB", **{"clip0.5": "Clip"})
    for c, t in tag.items():
        for dom, k in (("public", "Pub"), ("river", "Riv")):
            lines.append(_m(f"numViol{t}{k}", f"{viol[(c, dom)]:.0f}"))
    lo = min(viol[(c, dom)] for c in tag for dom in ("public", "river"))
    hi = max(viol[(c, dom)] for c in tag for dom in ("public", "river"))
    lines += [_m("numAbsViolLo", f"{lo:.0f}"), _m("numAbsViolHi", f"{hi:.0f}")]
    g = x.groupby(["controller", "domain"]).gain
    mean, med, p05, mn = g.mean(), g.median(), g.quantile(.05), g.min()
    gtag = dict(full="Full", ogd="Ogd", exact="Cert", exact_ogd="CertOgd", separate="Sep", abprod="AB",
                myopic="Myo")
    for c, t in gtag.items():
        for dom, k in (("public", "Pub"), ("river", "Riv")):
            lines += [_m(f"numGain{t}{k}", fmt(mean[(c, dom)])), _m(f"numMed{t}{k}", fmt(med[(c, dom)])),
                      _m(f"numPfive{t}{k}", fmt(p05[(c, dom)])), _m(f"numMin{t}{k}", fmt(mn[(c, dom)]))]
    for dom, k in (("public", "Pub"), ("river", "Riv")):
        lines.append(_m(f"numRetain{k}", f"{100 * mean[('exact_ogd', dom)] / mean[('ogd', dom)]:.0f}"))
    f = x[x.controller == "full"]
    lines += [_m("numIntroEttm", f"{f[(f.dataset == 'ETTm1') & (f.proposal == 'joint')].gain.mean():.1f}"),
              _m("numIntroSolar", f"{-f[(f.dataset == 'Solar-Energy') & (f.proposal == 'joint')].gain.mean():.0f}"),
              _m("numIntroFactor", f"{1 - f[f.proposal == 'joint_raw'].gain.min() / 100:.0f}")]
    good = x[x.proposal.isin(["route_constant_adagrad", "route_discrepancy_adagrad", "flat"])]
    gg = good.groupby(["domain", "controller"]).gain.mean()
    gl = good[good.controller == "exact"].groupby("domain").lam.mean()
    for dom, k in (("public", "Pub"), ("river", "Riv")):
        lines += [_m(f"numGoodRetain{k}", f"{100 * gg[(dom, 'exact')] / gg[(dom, 'full')]:.0f}"),
                  _m(f"numGoodBind{k}", f"{100 * (1 - gl[dom]):.0f}")]
    hi = d[(d.clock == "label") & (d.delay == 0) & (d.alpha == 0.1)
           & d.proposal.isin(["route_constant_adagrad", "route_discrepancy_adagrad", "flat"])]
    gh = hi.groupby(["domain", "controller"]).gain.mean()
    for dom, k in (("public", "Pub"), ("river", "Riv")):
        lines.append(_m(f"numGoodRetainHi{k}", f"{100 * gh[(dom, 'exact')] / gh[(dom, 'full')]:.0f}"))
    allg = x.groupby("controller").gain.mean()
    lines.append(_m("numAbsRetain", f"{100 * allg['exact_ogd'] / allg['ogd']:.0f}"))
    gap = gap_table(d).set_index(["clock", "delay", "alpha"])
    for (clock, delay, a), k in ((("label", 0, alpha), "Zero"), (("label", 24, alpha), "Delay"),
                                 (("window", 0, alpha), "Window"), (("label", 0, 0.01), "ZeroSmall")):
        r = gap.loc[(clock, delay, a)]
        lines += [_m(f"numDvol{k}", f"{r.dvol:.1f}"), _m(f"numDvolPn{k}", f"{r.dvol_p95:.1f}"),
                  _m(f"numMore{k}", f"{r.share_more:.0f}"), _m(f"numLess{k}", f"{r.share_less:.0f}"),
                  _m(f"numDgain{k}", f"{r.dgain:.2f}")]
    rg = RESULTS / "certified_reserve_gap_s4.csv"
    if rg.exists():
        r = pd.read_csv(rg)
        r["domain"] = np.where(r.dataset == "river", "river", "public")
        q = r.groupby(["domain", "proposal"])[["sep", "vin", "w1", "exact"]].sum()
        ratio = q.exact / q.sep
        lines += [_m("numGapLo", f"{100 * (1 - ratio.max()):.0f}"), _m("numGapHi", f"{100 * (1 - ratio.min()):.0f}"),
                  _m("numEqLo", f"{100 * r.groupby(['domain', 'proposal']).equal_share.mean().min():.0f}"),
                  _m("numEqHi", f"{100 * r.groupby(['domain', 'proposal']).equal_share.mean().max():.0f}")]
    vp = VIOL_PROFILE
    if vp.exists():
        v = pd.read_csv(vp)
        v["domain"] = np.where(v.dataset == "river", "river", "public")
        v = v[(v.alpha == alpha) & v.proposal.isin(ORDER)]
        for c, t in tag.items():
            y = v[v.controller == c]
            lines += [_m(f"numLate{t}", f"{100 * y.late.mean():.0f}"), _m(f"numFinal{t}", f"{100 * y.final.mean():.0f}")]
    st = RESULTS / "certified_analysis_s4" / "stride.csv"
    if st.exists():
        t_all = pd.read_csv(st)
        if "group" not in t_all:
            t_all["group"] = "ETTh"
        t_all = t_all[t_all.alpha == alpha]
        ext = t_all[t_all.group != "ETTh"]
        for stride, w in ((24, "TwentyFour"), (8, "Eight"), (12, "Twelve")):
            for delay, k in ((0, "Zero"), (24, "Delay")):
                y = ext[(ext.stride == stride) & (ext.delay == delay)]
                if y.empty:
                    continue
                lines += [_m(f"numExtMyo{w}{k}Lo", f"{y.myopic.min():.0f}"), _m(f"numExtMyo{w}{k}Hi", f"{y.myopic.max():.0f}"),
                          _m(f"numExtCold{w}{k}Lo", f"{y.t240.min():.1f}"), _m(f"numExtCold{w}{k}Hi", f"{y.t240.max():.1f}")]
        lines.append(_m("numExtCertViol", f"{t_all.exact_viol.max():.0f}"))
        t = t_all[t_all.group == "ETTh"]
        for stride in (1, 2, 4, 8, 12, 24):
            for delay, k in ((0, "Zero"), (24, "Delay")):
                y = t[(t.stride == stride) & (t.delay == delay)]
                if y.empty:
                    continue
                y = y.iloc[0]
                w = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 12: "Twelve", 24: "TwentyFour"}[stride]
                lines += [_m(f"numStrideMyo{w}{k}", f"{y.myopic:.0f}")]
                if "t240" in y and np.isfinite(y.t240):
                    lines += [_m(f"numStrideCold{w}{k}", f"{y.t240:.1f}"), _m(f"numStrideAll{w}{k}", f"{y['all']:.1f}")]
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n")
    print("numbers.tex:", len(lines), "macros")


if __name__ == "__main__":
    main()
