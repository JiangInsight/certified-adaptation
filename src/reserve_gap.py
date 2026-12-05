import argparse
import os
from multiprocessing import Pool
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import pandas as pd

from paths import RESULTS
from certificate import TAUS, entry_worst, pooled_sup, sorted_bound
from certify_eval import PROPOSALS


def stack(b, q, o):
    n, H, K = b.shape
    T = (o[:, None] + np.arange(H)).ravel()
    ii = np.repeat(np.arange(n), H)
    hh = np.tile(np.arange(H), n)
    order = np.lexsort((ii, T))
    T, ii, hh = T[order], ii[order], hh[order]
    U, start, count = np.unique(T, return_index=True, return_counts=True)
    M = int(count.max())
    rank = np.arange(len(T)) - np.repeat(start, count)
    row = np.repeat(np.arange(len(U)), count)
    B = np.full((len(U), M, K), np.nan)
    A = np.full((len(U), M, K), np.nan)
    B[row, rank] = b[ii, hh]
    A[row, rank] = q[ii, hh]
    return B, A, count


def series(path):
    z = np.load(path)
    o = z["t"].astype(np.int64)
    b = z["frozen"]
    rows = []
    for p in PROPOSALS:
        B, A, count = stack(b, z[p], o)
        sep = np.nansum(entry_worst(A - B, TAUS), axis=(1, 2))
        vin = np.zeros(len(B))
        for m in range(B.shape[1]):
            vin += pooled_sup(A[:, m:m + 1], B[:, m:m + 1])
        ex = np.zeros(len(B))
        w1 = np.zeros(len(B))
        for lo in range(0, len(B), 2048):
            sl = slice(lo, lo + 2048)
            ex[sl] = pooled_sup(A[sl], B[sl])
            w1[sl] = sorted_bound(A[sl], B[sl])
        multi = count > 1
        tol = 1e-9 * np.maximum(sep, 1e-300)
        rows.append(dict(dataset=Path(path).parent.name, site=Path(path).stem, proposal=p,
                         vintages=float(count.mean()), sep=sep.sum(), vin=vin.sum(), w1=w1.sum(), exact=ex.sum(),
                         equal_share=float(np.mean(ex[multi] >= sep[multi] - tol[multi])),
                         vin_equal_share=float(np.mean(ex[multi] >= vin[multi] - tol[multi]))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    files = sorted(p for p in (RESULTS / f"certified_proposals_s{args.stride}").glob("*/*.npz")
                   if not p.name.endswith(".tmp.npz"))
    rows = []
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(series, files):
            rows += r
    d = pd.DataFrame(rows)
    out = RESULTS / f"certified_reserve_gap_s{args.stride}.csv"
    d.to_csv(out, index=False)
    d["domain"] = np.where(d.dataset == "river", "river", "public")
    g = d.groupby(["domain", "proposal"])[["sep", "vin", "w1", "exact"]].sum()
    g = g.div(g["sep"], axis=0).drop(columns="sep")
    g["equal_share"] = d.groupby(["domain", "proposal"]).equal_share.mean()
    g["vin_equal_share"] = d.groupby(["domain", "proposal"]).vin_equal_share.mean()
    print(g.round(3).to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
