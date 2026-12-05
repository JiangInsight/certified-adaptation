import numpy as np
from numba import njit

MODES = {"exact": 0, "vintage": 1, "separate": 2, "w1": 3, "full": 4, "myopic": 5, "realized": 6}
TAUS = np.arange(1, 10) / 10


@njit(cache=True)
def _pin(q, y, taus):
    s = 0.
    for k in range(taus.shape[0]):
        e = y - q[k]
        s += max(taus[k] * e, (taus[k] - 1.) * e)
    return s / taus.shape[0]


@njit(cache=True)
def _worst(d, tau):
    return (1. - tau) * d if d > 0 else -tau * d


@njit(cache=True)
def _sup(A, B, cnt, taus):
    K = taus.shape[0]
    lin = 0.
    for m in range(cnt):
        for k in range(K):
            lin += (taus[k] - .5) * (B[m, k] - A[m, k])
    best = -1e300
    for m2 in range(cnt):
        for k2 in range(K):
            z = B[m2, k2]
            v = 0.
            for m in range(cnt):
                for k in range(K):
                    v += .5 * (abs(z - A[m, k]) - abs(z - B[m, k]))
            if v > best:
                best = v
    if cnt == 0:
        return 0.
    return max(0., best + lin)


@njit(cache=True)
def _w1(A, B, cnt, taus):
    K = taus.shape[0]
    if cnt == 0:
        return 0.
    a = np.sort(A[:cnt].copy().ravel())
    b = np.sort(B[:cnt].copy().ravel())
    lin = 0.
    for m in range(cnt):
        for k in range(K):
            lin += (taus[k] - .5) * (B[m, k] - A[m, k])
    w = 0.
    for r in range(a.shape[0]):
        w += .5 * abs(a[r] - b[r])
    return max(0., w + lin)


@njit(cache=True)
def _exact_new(lam, Z, za, oldv, bn, dn, taus):
    K = taus.shape[0]
    c = 0.
    for k in range(K):
        c += (taus[k] - .5) * dn[k]
    best = -1e300
    for r in range(za):
        z = Z[r]
        v = oldv[r] - lam * c
        for k in range(K):
            v += .5 * (abs(z - bn[k] - lam * dn[k]) - abs(z - bn[k]))
        if v > best:
            best = v
    return max(0., best)


@njit(cache=True)
def _reserve(mode, lam, R, rowT, oi, H, cnt, A, B, Zs, zas, oldvs, fixed, b_i, d_i, taus):
    K = taus.shape[0]
    tot = fixed
    if mode == 2:
        for h in range(H):
            for k in range(K):
                tot += lam * _worst(d_i[h, k], taus[k])
        return tot
    if mode == 1:
        tmpA = np.empty((1, K))
        tmpB = np.empty((1, K))
        for h in range(H):
            for k in range(K):
                tmpA[0, k] = b_i[h, k] + lam * d_i[h, k]
                tmpB[0, k] = b_i[h, k]
            tot += _sup(tmpA, tmpB, 1, taus)
        return tot
    for r in range(R):
        h = rowT[r] - oi
        covered = 0 <= h < H
        if mode == 0:
            if covered:
                tot += _exact_new(lam, Zs[r], zas[r], oldvs[r], b_i[h], d_i[h], taus)
        else:
            c = cnt[r]
            if covered:
                for k in range(K):
                    A[r, c, k] = b_i[h, k] + lam * d_i[h, k]
                    B[r, c, k] = b_i[h, k]
                c += 1
            tot += _w1(A[r], B[r], c, taus)
    return tot


@njit(cache=True)
def _run(b, q, y, o, s, alpha, mode, release, taus, iterations, tol):
    n, H, K = b.shape
    a = b.copy()
    lam = np.zeros(n)
    settled = np.zeros((n, H), np.bool_)
    out_real = np.zeros(n)
    out_budget = np.zeros(n)
    out_res = np.zeros(n)
    realized = 0.
    budget = 0.
    start = 0
    maxV = 1
    for i in range(n):
        v = 0
        for j in range(i, n):
            if o[j] < o[i] + H:
                v += 1
        if v > maxV:
            maxV = v
    for i in range(n):
        oi = o[i]
        for j in range(start, i):
            for h in range(H):
                if not settled[j, h] and release[j, h] <= oi:
                    settled[j, h] = True
                    if not np.isnan(y[j, h]):
                        realized += (_pin(a[j, h], y[j, h], taus) - _pin(b[j, h], y[j, h], taus)) / H
        while start < i:
            done = True
            for h in range(H):
                if not settled[start, h]:
                    done = False
                    break
            if done:
                start += 1
            else:
                break
        budget += alpha * s[i]
        d_i = q[i] - b[i]
        free = (budget - realized) * H * K
        if mode >= 4:
            if mode == 4:
                lam[i] = 1.
            elif mode == 6:
                lam[i] = 1. if realized <= budget else 0.
            else:
                w = 0.
                for h in range(H):
                    for k in range(K):
                        w += _worst(d_i[h, k], taus[k])
                if w <= free:
                    lam[i] = 1.
                elif w > 0.:
                    lam[i] = max(0., free) / w
                else:
                    lam[i] = 0.
        else:
            Tmin = oi
            for j in range(start, i):
                for h in range(H):
                    if not settled[j, h] and o[j] + h < Tmin:
                        Tmin = o[j] + h
            R = oi + H - Tmin
            rowT = np.arange(Tmin, oi + H)
            cnt = np.zeros(R, np.int64)
            A = np.full((R, maxV + 1, K), np.nan)
            B = np.full((R, maxV + 1, K), np.nan)
            fixed = 0.
            for j in range(start, i):
                for h in range(H):
                    if not settled[j, h]:
                        r = o[j] + h - Tmin
                        c = cnt[r]
                        for k in range(K):
                            A[r, c, k] = a[j, h, k]
                            B[r, c, k] = b[j, h, k]
                        cnt[r] = c + 1
                        if mode == 2:
                            for k in range(K):
                                fixed += _worst(a[j, h, k] - b[j, h, k], taus[k])
                        elif mode == 1:
                            fixed += _sup(A[r, c:c + 1], B[r, c:c + 1], 1, taus)
            Zs = np.zeros((R, (maxV + 1) * K))
            zas = np.zeros(R, np.int64)
            oldvs = np.zeros((R, (maxV + 1) * K))
            if mode == 0:
                for r in range(R):
                    h = rowT[r] - oi
                    covered = 0 <= h < H
                    za = 0
                    for m in range(cnt[r]):
                        for k in range(K):
                            Zs[r, za] = B[r, m, k]
                            za += 1
                    if covered:
                        for k in range(K):
                            Zs[r, za] = b[i, h, k]
                            za += 1
                    zas[r] = za
                    lin = 0.
                    for m in range(cnt[r]):
                        for k in range(K):
                            lin += (taus[k] - .5) * (B[r, m, k] - A[r, m, k])
                    for zi in range(za):
                        z = Zs[r, zi]
                        v = lin
                        for m in range(cnt[r]):
                            for k in range(K):
                                v += .5 * (abs(z - A[r, m, k]) - abs(z - B[r, m, k]))
                        oldvs[r, zi] = v
                    if not covered:
                        best = -1e300
                        for zi in range(za):
                            if oldvs[r, zi] > best:
                                best = oldvs[r, zi]
                        fixed += max(0., best)
            slack = tol * max(1., abs(free), H * K * (budget + abs(realized)))
            r0 = _reserve(mode, 0., R, rowT, oi, H, cnt, A, B, Zs, zas, oldvs, fixed, b[i], d_i, taus)
            if r0 > free + slack:
                raise ArithmeticError("zero action infeasible")
            if r0 > free:
                lam[i] = 0.
            elif mode == 2:
                slope = 0.
                for h in range(H):
                    for k in range(K):
                        slope += _worst(d_i[h, k], taus[k])
                if fixed + slope <= free:
                    lam[i] = 1.
                else:
                    lam[i] = max(0., (free - fixed)) / slope
            elif _reserve(mode, 1., R, rowT, oi, H, cnt, A, B, Zs, zas, oldvs, fixed, b[i], d_i, taus) <= free:
                lam[i] = 1.
            else:
                lo = 0.
                hi = 1.
                for _ in range(iterations):
                    mid = .5 * (lo + hi)
                    if _reserve(mode, mid, R, rowT, oi, H, cnt, A, B, Zs, zas, oldvs, fixed, b[i], d_i, taus) <= free:
                        lo = mid
                    else:
                        hi = mid
                lam[i] = lo
            out_res[i] = _reserve(mode, lam[i], R, rowT, oi, H, cnt, A, B, Zs, zas, oldvs, fixed, b[i], d_i, taus) / (H * K)
        for h in range(H):
            for k in range(K):
                a[i, h, k] = b[i, h, k] + lam[i] * d_i[h, k]
        out_real[i] = realized
        out_budget[i] = budget
    return a, lam, out_real, out_budget, out_res


def release_times(o, H, delay=0, clock="label"):
    o = np.asarray(o, np.int64)
    T = o[:, None] + np.arange(H)
    if clock == "label":
        return T + delay + 1
    first = np.searchsorted(o + H, T, side="right")
    return o[first] + H + delay


def certify(b, q, y, o, s, alpha, mode="exact", *, delay=0, clock="label", taus=TAUS,
            iterations=40, tol=1e-10):
    b = np.ascontiguousarray(b, float)
    q = np.ascontiguousarray(q, float)
    y = np.ascontiguousarray(y, float)
    o = np.ascontiguousarray(o, np.int64)
    s = np.ascontiguousarray(s, float)
    assert q.shape == b.shape and y.shape == b.shape[:2] and np.all(np.diff(o) > 0)
    rel = release_times(o, b.shape[1], delay, clock)
    a, lam, real, bud, res = _run(b, q, y, o, s, float(alpha), MODES[mode], rel,
                                  np.ascontiguousarray(taus, float), iterations, tol)
    return a, lam, dict(realized=real, budget=bud, reserve=res)
