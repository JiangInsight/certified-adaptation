import argparse
import os
from multiprocessing import Pool
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import pandas as pd

from paths import RESULTS
import fast
from certificate import charges
import certify_eval as E
from certify_eval import ALPHAS, EXTRA, PROPOSALS, lam_abprod, lam_ogd, self_score


def profile(path):
    z = np.load(path)
    y, o, b = z["truth"], z["t"].astype(np.int64), z["frozen"]
    n = len(b)
    s = E.scale_for(b, y, o)
    unit = max(float(np.mean(self_score(b))), 1e-12)
    cs = np.cumsum(s)
    rows = []
    for p in PROPOSALS + tuple(e for e in EXTRA if e in z.files):
        q = z[p]
        fixed = {"full": np.ones(n), "clip0.5": np.full(n, .5), "ogd": lam_ogd(b, q, y, o, unit),
                 "abprod": lam_abprod(b, q, y, o, unit)}
        for alpha in ALPHAS:
            B = alpha * cs
            acts = {k: b + v[:, None, None] * (q - b) for k, v in fixed.items()}
            for ctrl in ("myopic", "realized"):
                acts[ctrl] = fast.certify(b, q, y, o, s, alpha, ctrl)[0]
            for ctrl, a in acts.items():
                c = np.cumsum(charges(a, b, y))
                bad = c - B > 1e-9 * np.maximum(1., np.abs(B))
                k0 = n // 10
                rows.append(dict(dataset=Path(path).parent.name, site=Path(path).stem, proposal=p,
                                 controller=ctrl, alpha=alpha, any=bool(bad.any()), late=bool(bad[k0:].any()),
                                 final=bool(bad[-1]), ratio=float(c[-1] / max(B[-1], 1e-300)),
                                 first=float(np.argmax(bad) / n) if bad.any() else np.nan))
    return rows


def _init(scale):
    E.SCALE = scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--panel", default="")
    ap.add_argument("--scale", choices=("self", "realized"), default="realized")
    args = ap.parse_args()
    src = RESULTS / f"certified_proposals{args.panel}_s{args.stride}"
    files = sorted(p for p in src.glob("*/*.npz") if not p.name.endswith(".tmp.npz"))
    rows = []
    with Pool(args.workers, initializer=_init, initargs=(args.scale,)) as pool:
        for r in pool.imap_unordered(profile, files):
            rows += r
    d = pd.DataFrame(rows)
    tag = "" if args.scale == "self" else "_" + args.scale
    out = RESULTS / f"certified_violation_profile{args.panel}_s{args.stride}{tag}.csv"
    d.to_csv(out, index=False)
    d["domain"] = np.where(d.dataset == "river", "river", "public")
    g = d[d.alpha == .02].groupby(["domain", "controller"]).agg(
        any=("any", "mean"), late=("late", "mean"), final=("final", "mean"),
        ratio_med=("ratio", "median"), first_med=("first", "median"))
    print((g * [100, 100, 100, 1, 1]).round(2).to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
