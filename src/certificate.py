import numpy as np

TAUS = np.arange(1, 10) / 10
SAFE = ("exact", "vintage", "separate", "w1")
UNSAFE = ("full", "myopic", "realized")


def pinball(q, y, taus=TAUS):
    e = np.asarray(y, float)[..., None] - q
    return np.mean(np.maximum(taus * e, (taus - 1) * e), axis=-1)


def entry_worst(delta, taus=TAUS):
    return (1 - taus) * np.maximum(delta, 0) + taus * np.maximum(-delta, 0)


def pooled_sup(a, b, taus=TAUS):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    lead = a.shape[:-2]
    width = a.shape[-2] * a.shape[-1]
    A = a.reshape(*lead, width)
    B = b.reshape(*lead, width)
    T = np.broadcast_to(taus, a.shape).reshape(*lead, width)
    ok = np.isfinite(A) & np.isfinite(B)
    A0 = np.where(ok, A, 0.)
    B0 = np.where(ok, B, 0.)
    linear = np.sum(np.where(ok, (T - .5) * (B0 - A0), 0.), axis=-1)
    z = np.where(ok, B0, np.nan)[..., :, None]
    core = .5 * (np.abs(z - A0[..., None, :]) - np.abs(z - B0[..., None, :]))
    core = np.where(ok[..., None, :], core, 0.).sum(axis=-1)
    core = np.where(ok, core, -np.inf).max(axis=-1, initial=-np.inf)
    value = np.where(np.isfinite(core), core + linear, 0.)
    return np.maximum(value, 0.)


def sorted_bound(a, b, taus=TAUS):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    lead = a.shape[:-2]
    width = a.shape[-2] * a.shape[-1]
    A = a.reshape(*lead, width)
    B = b.reshape(*lead, width)
    T = np.broadcast_to(taus, a.shape).reshape(*lead, width)
    ok = np.isfinite(A) & np.isfinite(B)
    linear = np.sum(np.where(ok, (T - .5) * (np.where(ok, B, 0) - np.where(ok, A, 0)), 0.), axis=-1)
    As = np.sort(np.where(ok, A, np.inf), axis=-1)
    Bs = np.sort(np.where(ok, B, np.inf), axis=-1)
    fin = np.isfinite(As)
    w1 = .5 * np.where(fin, np.abs(np.where(fin, As, 0) - np.where(fin, Bs, 0)), 0.).sum(axis=-1)
    return np.maximum(w1 + linear, 0.)


class _Book:

    def __init__(self, mode, old_a, old_b, rows_old, n_rows, new_rows, bn, dn, taus):
        self.mode, self.taus = mode, taus
        self.R = n_rows
        K = len(taus)
        if mode == "separate":
            self.fixed = entry_worst(old_a - old_b, taus).sum()
            self.slope = entry_worst(dn, taus).sum()
            return
        if mode == "vintage":
            self.fixed = pooled_sup(old_a[:, None, :], old_b[:, None, :], taus).sum()
            self.bn, self.dn = bn, dn
            return
        counts = np.bincount(rows_old, minlength=n_rows) if len(rows_old) else np.zeros(n_rows, int)
        M = int(counts.max(initial=0)) + 1
        A = np.full((n_rows, M, K), np.nan)
        B = np.full((n_rows, M, K), np.nan)
        if len(rows_old):
            order = np.argsort(rows_old, kind="stable")
            r = rows_old[order]
            slot = np.arange(len(r)) - np.searchsorted(r, r)
            A[r, slot] = old_a[order]
            B[r, slot] = old_b[order]
        self.A, self.B, self.new_rows, self.bn, self.dn = A, B, new_rows, bn, dn
        if mode == "exact":
            Z = B.reshape(n_rows, -1).copy()
            Z[new_rows, (M - 1) * K:] = bn
            ok = np.isfinite(A.reshape(n_rows, -1))
            A0 = np.where(ok, A.reshape(n_rows, -1), 0.)
            B0 = np.where(ok, B.reshape(n_rows, -1), 0.)
            T = np.broadcast_to(taus, A.shape).reshape(n_rows, -1)
            lin = np.where(ok, (T - .5) * (B0 - A0), 0.).sum(-1)
            core = .5 * (np.abs(Z[:, :, None] - A0[:, None, :]) - np.abs(Z[:, :, None] - B0[:, None, :]))
            self.old = np.where(ok[:, None, :], core, 0.).sum(-1) + lin[:, None]
            self.Z = Z
            self.anchor = np.isfinite(Z)
            self.newmask = np.zeros(n_rows, bool)
            self.newmask[new_rows] = True

    def reserve(self, lam):
        taus = self.taus
        if self.mode == "separate":
            return self.fixed + lam * self.slope
        if self.mode == "vintage":
            a = (self.bn + lam * self.dn)[:, None, :]
            return self.fixed + pooled_sup(a, self.bn[:, None, :], taus).sum()
        if self.mode == "w1":
            A = self.A.copy()
            B = self.B.copy()
            A[self.new_rows, -1] = self.bn + lam * self.dn
            B[self.new_rows, -1] = self.bn
            return sorted_bound(A, B, taus).sum()
        value = self.old.copy()
        z = self.Z[self.new_rows]
        bn, dn = self.bn, self.dn
        add = .5 * (np.abs(z[:, :, None] - bn[:, None, :] - lam * dn[:, None, :])
                    - np.abs(z[:, :, None] - bn[:, None, :])).sum(-1)
        add -= lam * ((taus - .5) * dn).sum(-1)[:, None]
        value[self.new_rows] += add
        value = np.where(self.anchor, value, -np.inf).max(-1)
        return np.maximum(value, 0.).sum()


def certify(b, q, y, o, s, alpha, mode="exact", *, delay=0, clock="label",
            taus=TAUS, iterations=40, tol=1e-10):
    b = np.asarray(b, float)
    q = np.asarray(q, float)
    y = np.asarray(y, float)
    o = np.asarray(o, np.int64)
    n, H, K = b.shape
    assert q.shape == b.shape and y.shape == (n, H) and o.shape == (n,)
    assert np.all(np.diff(o) > 0) and np.all(np.asarray(s) >= 0)
    a = b.copy()
    lam = np.zeros(n)
    settled = np.zeros((n, H), bool)
    realized = 0.
    budget = 0.
    start = 0
    diag = dict(realized=np.zeros(n), budget=np.zeros(n), reserve=np.zeros(n))
    hs = np.arange(H)
    for i in range(n):
        oi = int(o[i])
        for j in range(start, i):
            if clock == "label":
                rel = (o[j] + hs) < oi - delay
            else:
                first = np.searchsorted(o + H, o[j] + hs, side="right")
                rel = (o[first] + H - 1) < oi - delay
            new = rel & ~settled[j]
            if new.any():
                yy = y[j, new]
                m = np.isfinite(yy)
                if m.any():
                    ex = pinball(a[j, new][m], yy[m], taus) - pinball(b[j, new][m], yy[m], taus)
                    realized += ex.sum() / H
                settled[j, new] = True
        while start < i and settled[start].all():
            start += 1
        budget += alpha * float(s[i])
        delta = q[i] - b[i]
        if mode in UNSAFE:
            if mode == "full":
                lam[i] = 1.
            elif mode == "realized":
                lam[i] = 1. if realized <= budget else 0.
            else:
                w = entry_worst(delta, taus).sum() / (H * K)
                free = budget - realized
                lam[i] = 1. if w <= free else (max(0., free) / w if w > 0 else 0.)
        elif mode.startswith("clip"):
            lam[i] = float(mode[4:])
        else:
            jj, hh = np.nonzero(~settled[start:i])
            jj = jj + start
            T_old = o[jj] + hh
            T_new = oi + hs
            U, inv = np.unique(np.concatenate([T_old, T_new]), return_inverse=True)
            rows_old = inv[:len(T_old)]
            new_rows = inv[len(T_old):]
            book = _Book(mode, a[jj, hh], b[jj, hh], rows_old, len(U), new_rows,
                         b[i], delta, taus)
            scale = H * K
            free = (budget - realized) * scale
            slack = tol * max(1., abs(free), scale * (budget + abs(realized)))
            r0 = book.reserve(0.)
            if r0 > free + slack:
                raise ArithmeticError(f"zero action infeasible at issue {i}: {r0} > {free}")
            if r0 > free:
                lam[i] = 0.
            elif book.reserve(1.) <= free:
                lam[i] = 1.
            else:
                lo, hi = 0., 1.
                for _ in range(iterations):
                    mid = .5 * (lo + hi)
                    if book.reserve(mid) <= free:
                        lo = mid
                    else:
                        hi = mid
                lam[i] = lo
            diag["reserve"][i] = book.reserve(lam[i]) / scale
        a[i] = b[i] + lam[i] * delta
        diag["realized"][i] = realized
        diag["budget"][i] = budget
    return a, lam, diag


def charges(a, b, y, taus=TAUS):
    m = np.isfinite(y)
    yy = np.where(m, y, 0.)
    ex = pinball(a, yy, taus) - pinball(b, yy, taus)
    return np.where(m, ex, 0.).sum(-1) / y.shape[1]


def breaches(a, b, y, s, alpha, taus=TAUS, tol=1e-9):
    c = np.cumsum(charges(a, b, y, taus))
    B = alpha * np.cumsum(s)
    over = c - B
    bad = over > tol * np.maximum(1., np.abs(B))
    return int(bad.sum()), float(np.max(over, initial=0.))
