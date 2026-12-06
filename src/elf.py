import argparse
import os
from multiprocessing import Pool
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

from paths import RESULTS


class Forecaster:
    def __init__(self, L, H, alpha=.9, lam=20.):
        self.L, self.H = L, H
        lk = int(np.floor(alpha * L))
        self.keep = np.r_[0:lk - lk // 2, L - lk // 2:L]
        self.hk = int(np.floor(alpha * H / 2))
        d = len(self.keep)
        self.G = lam * np.eye(d, dtype=complex)
        self.C = np.zeros((d, self.hk), dtype=complex)
        self.W = None
        self.n, self.mean, self.m2 = 0, np.zeros(L), np.zeros(L)

    def _welford(self, X):
        for row in X:
            self.n += 1
            delta = row - self.mean
            self.mean += delta / self.n
            self.m2 += delta * (row - self.mean)

    def sigma(self):
        return np.sqrt(np.maximum(self.m2 / max(self.n - 1, 1), 1e-12))

    def fit(self, X, Y):
        mu = X.mean(1, keepdims=True)
        X, Y = X - mu, Y - mu
        self._welford(X)
        Xf = np.fft.fft(X / self.sigma(), axis=1)[:, self.keep]
        Yf = np.fft.rfft(Y, axis=1)[:, :self.hk]
        self.G += Xf.conj().T @ Xf
        self.C += Xf.conj().T @ Yf
        self.W = np.linalg.solve(self.G, self.C)

    def predict(self, x):
        mu = x.mean()
        xf = np.fft.fft((x - mu) / self.sigma())[self.keep]
        yf = np.zeros(self.H // 2 + 1, dtype=complex)
        yf[:self.hk] = xf @ self.W
        return np.fft.irfft(yf, n=self.H) + mu


def mase(f, y, x):
    ok = np.isfinite(y)
    if not ok.any():
        return np.nan
    scale = max(float(np.mean(np.abs(np.diff(x)))), 1e-8)
    return float(np.mean(np.abs(f[ok] - y[ok]))) / scale


def run(x, med, y, t, H, M=200, eta=.5, B=5, warm=5):
    n, L = x.shape
    fc = Forecaster(L, H)
    ef = np.full((n, H), np.nan)
    w = np.ones(n)
    used = np.zeros(n, bool)
    scored = np.zeros(n, bool)
    w_slow, w_fast, beta = .5, .5, .5
    hist = []
    updates = 0
    nxt = t[0] + M
    for i in range(n):
        while nxt <= t[i]:
            new = np.flatnonzero(~used & (t + H <= nxt))
            used[new] = True
            full = new[np.isfinite(y[new]).all(1)]
            if len(full):
                fc.fit(x[full], y[full])
                updates += 1
            done = np.flatnonzero(~scored & (t + H <= nxt) & np.isfinite(ef[:, 0]))
            scored[t + H <= nxt] = True
            if len(done):
                loss = lambda f: np.nanmean([mase(f[k], y[j], x[j]) for k, j in enumerate(done)])
                l1, l2 = loss(med[done]), loss(ef[done])
                ls = loss(w_slow * med[done] + (1 - w_slow) * ef[done])
                lf = loss(w_fast * med[done] + (1 - w_fast) * ef[done])
                if np.isfinite([l1, l2, ls, lf]).all():
                    hist.append((l1, l2))
                    a, b = w_slow * np.exp(-eta * l1), (1 - w_slow) * np.exp(-eta * l2)
                    w_slow = a / (a + b) if a + b > 0 else w_slow
                    s = np.sum(hist[-(B + 1):], axis=0)
                    e = np.exp(-eta * (s - s.min()))
                    w_fast = e[0] / e.sum()
                    a, b = beta * np.exp(-eta * lf), (1 - beta) * np.exp(-eta * ls)
                    beta = a / (a + b) if a + b > 0 else beta
            nxt += M
        if fc.W is not None:
            ef[i] = fc.predict(x[i])
            if updates > warm:
                w[i] = beta * w_fast + (1 - beta) * w_slow
    return ef, w


def build(path):
    out = RESULTS / "certified_proposals_elf_s4" / Path(path).parent.name / Path(path).name
    if out.exists():
        return str(out), "exists"
    z = np.load(path)
    x = np.concatenate((z["train_x"], z["test_x"])).astype(float)
    q = np.sort(np.concatenate((z["train_q"], z["test_q"])).astype(float), axis=-1)
    y = np.concatenate((z["train_y"], z["test_y"])).astype(float)
    t = np.concatenate((z["train_t"], z["test_t"])).astype(np.int64)
    n = len(z["train_t"])
    H = y.shape[1]
    med = q[:, :, q.shape[2] // 2]
    ef, w = run(x, med, y, t, H)
    shift = np.where(np.isfinite(ef), (1 - w)[:, None] * (ef - med), 0.)
    elf = np.sort(q + shift[..., None], axis=-1)[n:]
    main = np.load(RESULTS / "certified_proposals_s4" / Path(path).parent.name / Path(path).name)
    assert np.allclose(main["frozen"], q[n:]) and np.array_equal(main["t"], t[n:])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, truth=main["truth"], t=main["t"], frozen=main["frozen"], elf=elf,
                        elf_weight=w[n:])
    tmp.replace(out)
    return str(out), f"built w_test={w[n:].mean():.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    files = sorted(str(p) for p in (RESULTS / "certified_overlap_s4").glob("*/*.npz")
                   if not p.name.endswith(".tmp.npz"))
    with Pool(args.workers) as pool:
        for k, (p, msg) in enumerate(pool.imap_unordered(build, files)):
            print(k + 1, "/", len(files), Path(p).parent.name, Path(p).stem, msg, flush=True)


if __name__ == "__main__":
    main()
