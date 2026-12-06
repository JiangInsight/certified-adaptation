import argparse
import os
import traceback
from multiprocessing import Pool
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import pandas as pd

from paths import RESULTS
import fast
from certificate import TAUS, breaches, pinball

PROPOSALS = ("route_constant_adagrad", "route_discrepancy_adagrad", "flat", "target", "joint", "local",
             "covariate", "covariate_online", "target_raw", "joint_raw", "local_raw",
             "route_constant_sgd", "route_joint_sgd")
VARIANTS = {"interval": ([0, 8], np.array([.1, .9]), PROPOSALS),
            "crps": (list(range(9)), (np.arange(9) + .5) / 9, PROPOSALS),
            "elf": (list(range(9)), TAUS, ("elf",))}
SOURCE = {"elf": "certified_proposals_elf_s4"}
ALPHAS = (0.01, 0.02, 0.05, 0.1)


def self_score(b, taus):
    e = b[..., None, :] - b[..., :, None]
    t = taus[:, None]
    return np.mean(np.maximum(t * e, (t - 1) * e), axis=(-1, -2)).mean(-1)


def realized_scale(b, y, o, fallback, taus, lag=24, window=720):
    n, H, _ = b.shape
    m = np.isfinite(y)
    t = (o[:, None] + np.arange(H))[m]
    loss = pinball(b, np.where(m, y, 0.), taus)[m]
    order = np.argsort(t, kind="stable")
    t, loss = t[order], loss[order]
    c = np.concatenate(([0.], np.cumsum(loss)))
    hi = np.searchsorted(t, o - lag, side="left")
    lo = np.searchsorted(t, o - lag - window, side="left")
    cnt = hi - lo
    out = np.array(fallback, float, copy=True)
    ok = cnt >= H
    out[ok] = (c[hi] - c[lo])[ok] / cnt[ok]
    return out


def score(a, y, taus):
    m = np.isfinite(y)
    return float(pinball(a, np.where(m, y, 0.), taus)[m].mean())


def lam_ogd(b, q, y, o, unit, taus, start=.5):
    n, H, _ = b.shape
    lam = np.zeros(n)
    w = start
    j = 0
    cnt = 0
    for i in range(n):
        while j < i and o[j] + H <= o[i]:
            ok = np.isfinite(y[j])
            if ok.any():
                d = (q[j] - b[j])[ok]
                a = b[j][ok] + lam[j] * d
                g = np.mean(d / unit * ((a >= y[j, ok, None]) - taus))
                cnt += 1
                w = float(np.clip(w - .5 / np.sqrt(cnt) * np.clip(g, -1, 1), 0, 1))
            j += 1
        lam[i] = w
    return lam


def lam_abprod(b, q, y, o, unit, taus):
    n, H, _ = b.shape
    eta = min(.5, np.sqrt(np.log(max(n, 2)) / max(n, 2)))
    wa, wb = eta, 1 - eta
    lam = np.zeros(n)
    j = 0
    for i in range(n):
        while j < i and o[j] + H <= o[i]:
            ok = np.isfinite(y[j])
            if ok.any():
                la = pinball(q[j][ok], y[j, ok], taus).mean() / unit
                lb = pinball(b[j][ok], y[j, ok], taus).mean() / unit
                wa *= 1 + eta * float(np.clip(lb - la, -1, 1))
                wa = max(wa, 1e-300)
            j += 1
        lam[i] = wa / (wa + wb)
    return lam


def run_variant(z, path, cols, taus, proposals):
    y, o = z["truth"], z["t"].astype(np.int64)
    b = np.ascontiguousarray(z["frozen"][..., cols])
    n = b.shape[0]
    s = realized_scale(b, y, o, self_score(b, taus), taus)
    unit = max(float(np.mean(self_score(b, taus))), 1e-12)
    meta = dict(dataset=Path(path).parent.name, site=Path(path).stem, n=n, frozen=score(b, y, taus))
    rows = []
    alpha = .02

    def add(p, ctrl, a, lam, vol):
        nb, over = breaches(a, b, y, s, alpha, taus)
        rows.append(dict(**meta, proposal=p, controller=ctrl, alpha=alpha, clock="label", delay=0,
                         pinball=score(a, y, taus), lam=float(np.mean(lam)),
                         volume=float(np.abs(a - b).sum() / vol) if vol > 0 else 1.,
                         breaches=nb, overshoot=over / max(alpha * s.sum(), 1e-12),
                         unsorted=float(np.mean(np.diff(z[p][..., cols], axis=-1) < 0)) if len(cols) > 1 else 0.))
    for p in proposals:
        q = np.ascontiguousarray(z[p][..., cols])
        vol = np.abs(q - b).sum()
        add(p, "full", q, np.ones(n), vol)
        lo = lam_ogd(b, q, y, o, unit, taus)
        for name, lam in (("ogd", lo), ("abprod", lam_abprod(b, q, y, o, unit, taus)), ("clip0.5", np.full(n, .5))):
            add(p, name, b + lam[:, None, None] * (q - b), lam, vol)
        for ctrl in ("exact", "separate", "myopic", "realized"):
            a, lam, _ = fast.certify(b, q, y, o, s, alpha, ctrl, taus=taus)
            add(p, ctrl, a, lam, vol)
        qo = b + lo[:, None, None] * (q - b)
        a, lam, _ = fast.certify(b, qo, y, o, s, alpha, "exact", taus=taus)
        add(p, "exact_ogd", a, lam * lo, vol)
    return rows


def run_sweep(z, path):
    y, o = z["truth"], z["t"].astype(np.int64)
    b = z["frozen"]
    n = b.shape[0]
    s = realized_scale(b, y, o, self_score(b, TAUS), TAUS)
    meta = dict(dataset=Path(path).parent.name, site=Path(path).stem, n=n, frozen=score(b, y, TAUS))
    rows = []
    for p in PROPOSALS:
        q = z[p]
        vol = np.abs(q - b).sum()
        rows.append(dict(**meta, proposal=p, controller="full", alpha=np.nan, delay=0, pinball=score(q, y, TAUS),
                         lam=1., bind=0., volume=1., breaches=np.nan))
        for delay in (0, 24):
            for alpha in ALPHAS:
                for ctrl in ("exact", "separate"):
                    a, lam, _ = fast.certify(b, q, y, o, s, alpha, ctrl, delay=delay)
                    nb, _ = breaches(a, b, y, s, alpha)
                    rows.append(dict(**meta, proposal=p, controller=ctrl, alpha=alpha, delay=delay,
                                     pinball=score(a, y, TAUS), lam=float(np.mean(lam)),
                                     bind=float(np.mean(lam < 1 - 1e-9)),
                                     volume=float(np.abs(a - b).sum() / vol) if vol > 0 else 1., breaches=nb))
    return rows


def job(args):
    path, task = args
    out = RESULTS / (f"certified_eval_s4_realized_{task}_cache" if task in VARIANTS
                              else "certified_sweep_s4_cache") / f"{Path(path).parent.name}__{Path(path).stem}.csv"
    if out.exists() and out.stat().st_mtime >= Path(path).stat().st_mtime:
        return task, len(pd.read_csv(out))
    try:
        z = np.load(path)
        rows = run_sweep(z, path) if task == "sweep" else run_variant(z, path, *VARIANTS[task])
    except Exception:
        print(path, task, traceback.format_exc(), flush=True)
        return task, 0
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out.with_suffix(".tmp"), index=False)
    os.replace(out.with_suffix(".tmp"), out)
    return task, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tasks", nargs="*", default=["interval", "crps", "sweep"])
    args = ap.parse_args()
    jobs = []
    for t in args.tasks:
        src = RESULTS / SOURCE.get(t, "certified_proposals_s4")
        jobs += [(str(f), t) for f in sorted(src.glob("*/*.npz")) if not f.name.endswith(".tmp.npz")]
    with Pool(args.workers) as pool:
        for k, (t, nrows) in enumerate(pool.imap_unordered(job, jobs)):
            print(k + 1, "/", len(jobs), t, nrows, flush=True)
    for t in args.tasks:
        folder = RESULTS / (f"certified_eval_s4_realized_{t}_cache" if t in VARIANTS else "certified_sweep_s4_cache")
        d = pd.concat((pd.read_csv(f) for f in sorted(folder.glob("*.csv"))), ignore_index=True)
        out = folder.with_name(folder.name.replace("_cache", "") + ".csv")
        d.to_csv(out, index=False)
        print("wrote", out, len(d))


if __name__ == "__main__":
    main()
