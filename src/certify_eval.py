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
ALPHAS = (0.01, 0.02, 0.05, 0.1)
CERT = ("exact", "vintage", "separate")
UNSAFE = ("myopic", "realized")
CLOCKS = (("label", 0), ("label", 24), ("window", 0))
EXTRA = ("upgrade", "ft_full", "ft_lora")
SCALE = "realized"


def lam_ogd(b, q, y, o, unit, start=.5):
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
                g = np.mean(d / unit * ((a >= y[j, ok, None]) - TAUS))
                cnt += 1
                w = float(np.clip(w - .5 / np.sqrt(cnt) * np.clip(g, -1, 1), 0, 1))
            j += 1
        lam[i] = w
    return lam


def lam_abprod(b, q, y, o, unit):
    n, H, _ = b.shape
    eta = min(.5, np.sqrt(np.log(max(n, 2)) / max(n, 2)))
    wa, wb = eta, 1 - eta
    lam = np.zeros(n)
    j = 0
    for i in range(n):
        while j < i and o[j] + H <= o[i]:
            ok = np.isfinite(y[j])
            if ok.any():
                la = pinball(q[j][ok], y[j, ok]).mean() / unit
                lb = pinball(b[j][ok], y[j, ok]).mean() / unit
                wa *= 1 + eta * float(np.clip(lb - la, -1, 1))
                wa = max(wa, 1e-300)
            j += 1
        lam[i] = wa / (wa + wb)
    return lam


def self_score(b):
    e = b[..., None, :] - b[..., :, None]
    t = TAUS[:, None]
    return np.mean(np.maximum(t * e, (t - 1) * e), axis=(-1, -2)).mean(-1)


def realized_scale(b, y, o, fallback, lag=24, window=720):
    n, H, _ = b.shape
    m = np.isfinite(y)
    t = (o[:, None] + np.arange(H))[m]
    loss = pinball(b, np.where(m, y, 0.))[m]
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


def scale_for(b, y, o):
    s = self_score(b)
    return s if SCALE == "self" else realized_scale(b, y, o, s)


def score(a, y):
    m = np.isfinite(y)
    return float(pinball(a, np.where(m, y, 0.))[m].mean())


LITE = False
LITE_PROPOSALS = ("route_constant_adagrad", "flat", "target", "joint", "covariate", "target_raw", "joint_raw")


def run_lite(path):
    z = np.load(path)
    y, o = z["truth"], z["t"].astype(np.int64)
    b = z["frozen"]
    n = b.shape[0]
    s = scale_for(b, y, o)
    meta = dict(dataset=Path(path).parent.name, site=Path(path).stem, n=n, frozen=score(b, y))
    rows = []
    for p in LITE_PROPOSALS:
        q = z[p]
        vol = np.abs(q - b).sum()
        for clock, delay in (("label", 0), ("label", 24)):
            for alpha in ALPHAS:
                for ctrl in ("exact", "vintage", "separate", "myopic", "realized"):
                    a, lam, _ = fast.certify(b, q, y, o, s, alpha, ctrl, delay=delay, clock=clock)
                    nb, over = breaches(a, b, y, s, alpha)
                    rows.append(dict(**meta, proposal=p, controller=ctrl, alpha=alpha, clock=clock, delay=delay,
                                     pinball=score(a, y), lam=float(np.mean(lam)),
                                     volume=float(np.abs(a - b).sum() / vol) if vol > 0 else 1.,
                                     lam_first=float(np.mean(lam[:50])),
                                     lam_t240=float(np.mean(lam[o - o[0] < 240])),
                                     lam_t720=float(np.mean(lam[o - o[0] < 720])),
                                     breaches=nb, overshoot=over / max(alpha * s.sum(), 1e-12)))
    return rows


def run(path):
    if LITE:
        return run_lite(path)
    z = np.load(path)
    y, o = z["truth"], z["t"].astype(np.int64)
    b = z["frozen"]
    n, H, K = b.shape
    s = scale_for(b, y, o)
    base = score(b, y)
    unit = max(float(np.mean(self_score(b))), 1e-12)
    rows = []
    meta = dict(dataset=Path(path).parent.name, site=Path(path).stem, n=n, frozen=base)

    def add(p, ctrl, alpha, clock, delay, a, lam):
        nb, over = breaches(a, b, y, s, alpha) if alpha else (np.nan, np.nan)
        vol = np.abs(z[p] - b).sum()
        rows.append(dict(**meta, proposal=p, controller=ctrl, alpha=alpha, clock=clock, delay=delay,
                         pinball=score(a, y), lam=float(np.mean(lam)),
                         volume=float(np.abs(a - b).sum() / vol) if vol > 0 else 1.,
                         breaches=nb, overshoot=over / max(alpha * s.sum(), 1e-12) if alpha else np.nan))

    alphas = ALPHAS
    for p in PROPOSALS + tuple(e for e in EXTRA if e in z.files):
        q = z[p]
        for alpha in alphas:
            add(p, "full", alpha, "label", 0, q, np.ones(n))
        lo = lam_ogd(b, q, y, o, unit)
        for name, lam in (("ogd", lo), ("abprod", lam_abprod(b, q, y, o, unit)),
                          ("clip0.5", np.full(n, .5))):
            a = b + lam[:, None, None] * (q - b)
            for alpha in alphas:
                add(p, name, alpha, "label", 0, a, lam)
        qo = b + lo[:, None, None] * (q - b)
        for alpha in alphas:
            a, lam, _ = fast.certify(b, qo, y, o, s, alpha, "exact")
            add(p, "exact_ogd", alpha, "label", 0, a, lam * lo)
        for clock, delay in CLOCKS:
            for alpha in ALPHAS:
                if (clock, delay) != ("label", 0) and alpha not in (0.02, 0.05):
                    continue
                for ctrl in CERT + UNSAFE:
                    a, lam, _ = fast.certify(b, q, y, o, s, alpha, ctrl, delay=delay, clock=clock)
                    add(p, ctrl, alpha, clock, delay, a, lam)
            if (clock, delay) == ("label", 0):
                a, lam, _ = fast.certify(b, q, y, o, s, .02, "w1")
                add(p, "w1", .02, clock, delay, a, lam)
    return rows


CACHE = None


def safe(path):
    out = CACHE / f"{Path(path).parent.name}__{Path(path).stem}.csv" if CACHE else None
    if out is not None and out.exists() and out.stat().st_mtime >= Path(path).stat().st_mtime:
        return pd.read_csv(out).to_dict("records")
    try:
        rows = run(path)
    except Exception:
        print(path, traceback.format_exc(), flush=True)
        return []
    if out is not None:
        pd.DataFrame(rows).to_csv(out.with_suffix(".tmp"), index=False)
        os.replace(out.with_suffix(".tmp"), out)
    return rows


def _init(cache, lite=False, scale="realized"):
    global CACHE, LITE, SCALE
    CACHE = cache
    LITE = lite
    SCALE = scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="")
    ap.add_argument("--lite", action="store_true")
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--panel", default="")
    ap.add_argument("--scale", choices=("self", "realized"), default="realized")
    args = ap.parse_args()
    if not args.tag:
        args.tag = "_realized" if args.scale == "realized" else ""
        if args.lite and args.stride == 4:
            args.tag = "_lite" + args.tag
    src = RESULTS / f"certified_proposals{args.panel}_s{args.stride}"
    files = sorted(p for p in src.glob("*/*.npz") if not p.name.endswith(".tmp.npz")
                   and (args.names is None or p.parent.name in args.names))
    cache = RESULTS / f"certified_eval{args.panel}_s{args.stride}{args.tag}_cache"
    cache.mkdir(exist_ok=True)
    rows = []
    with Pool(args.workers, initializer=_init, initargs=(cache, args.lite, args.scale)) as pool:
        for k, r in enumerate(pool.imap_unordered(safe, files)):
            rows += r
            print(k + 1, "/", len(files), flush=True)
    out = RESULTS / f"certified_eval{args.panel}_s{args.stride}{args.tag}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()
