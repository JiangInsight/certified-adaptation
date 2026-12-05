import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from certificate import (TAUS, _Book, breaches, certify, entry_worst, pinball,
                         pooled_sup, sorted_bound)

GRID = np.arange(-40, 40.001, .25)


def brute(a, b, taus):
    a = np.asarray(a, float).reshape(-1, len(taus))
    b = np.asarray(b, float).reshape(-1, len(taus))
    ok = np.isfinite(a).all(1)
    a, b = a[ok], b[ok]
    if not len(a):
        return 0.
    v = (pinball(a[None], GRID[:, None], taus) - pinball(b[None], GRID[:, None], taus)).sum(1) * len(taus)
    return max(0., v.max())


def test_pooled_sup_matches_grid():
    rng = np.random.default_rng(0)
    taus = np.array([.1, .5, .9])
    for _ in range(400):
        m = rng.integers(1, 4)
        b = np.sort(rng.integers(-5, 6, (m, 3)), 1).astype(float)
        a = np.sort(rng.integers(-5, 6, (m, 3)), 1).astype(float)
        np.testing.assert_allclose(pooled_sup(a, b, taus), brute(a, b, taus), atol=1e-12)
        assert sorted_bound(a, b, taus) >= pooled_sup(a, b, taus) - 1e-12
        sep = entry_worst(a - b, taus).sum()
        assert sep >= sorted_bound(a, b, taus) - 1e-12


def test_entry_worst():
    for d, t in itertools.product((-2., -.5, 0., .5, 3.), TAUS):
        g = (np.maximum(t * (GRID - 0 - d), (t - 1) * (GRID - d)) - np.maximum(t * GRID, (t - 1) * GRID)).max()
        np.testing.assert_allclose(entry_worst(np.array(d), t), g, atol=1e-12)


def test_book_reserve_brute():
    rng = np.random.default_rng(1)
    taus = np.array([.1, .5, .9])
    K = 3
    for trial in range(120):
        R = rng.integers(1, 5)
        P = rng.integers(0, 7)
        rows_old = rng.integers(0, R, P)
        old_b = np.sort(rng.integers(-4, 5, (P, K)), 1).astype(float)
        old_a = np.sort(rng.integers(-4, 5, (P, K)), 1).astype(float)
        new_rows = np.unique(rng.integers(0, R, rng.integers(1, R + 1)))
        used = np.union1d(rows_old, new_rows)
        remap = {r: k for k, r in enumerate(used)}
        rows_old = np.array([remap[r] for r in rows_old], int)
        new_rows = np.array([remap[r] for r in new_rows], int)
        R = len(used)
        bn = np.sort(rng.integers(-4, 5, (len(new_rows), K)), 1).astype(float)
        qn = np.sort(rng.integers(-4, 5, (len(new_rows), K)), 1).astype(float)
        dn = 4 * (qn - bn)
        for mode in ("exact", "vintage", "separate", "w1"):
            book = _Book(mode, old_a, old_b, rows_old, R, new_rows, bn, dn, taus)
            for lam in (0., .25, .5, 1.):
                an = bn + lam * dn
                if mode == "exact":
                    want = 0.
                    for r in range(R):
                        A = list(old_a[rows_old == r])
                        B = list(old_b[rows_old == r])
                        if r in new_rows:
                            k = int(np.flatnonzero(new_rows == r)[0])
                            A.append(an[k])
                            B.append(bn[k])
                        want += brute(np.array(A), np.array(B), taus)
                elif mode == "vintage":
                    want = sum(brute(x[None], y[None], taus) for x, y in zip(old_a, old_b))
                    want += sum(brute(x[None], y[None], taus) for x, y in zip(an, bn))
                elif mode == "separate":
                    want = entry_worst(old_a - old_b, taus).sum() + entry_worst(an - bn, taus).sum()
                else:
                    want = None
                got = book.reserve(lam)
                if want is not None:
                    np.testing.assert_allclose(got, want, atol=1e-9, err_msg=f"{mode} {lam} {trial}")
            ex = _Book("exact", old_a, old_b, rows_old, R, new_rows, bn, dn, taus)
            w1 = _Book("w1", old_a, old_b, rows_old, R, new_rows, bn, dn, taus)
            se = _Book("separate", old_a, old_b, rows_old, R, new_rows, bn, dn, taus)
            for lam in (0., .5, 1.):
                assert ex.reserve(lam) <= w1.reserve(lam) + 1e-9 <= se.reserve(lam) + 2e-9


def _random_series(rng, n, H, stride, K=9):
    o = np.arange(n) * stride
    level = np.cumsum(rng.normal(size=o[-1] + H))
    base = level[o][:, None, None] + np.sort(rng.normal(size=(n, H, K)), -1) * 2
    prop = base + rng.normal(size=(n, H, 1)) * 3 + np.sort(rng.normal(size=(n, H, K)), -1)
    prop = np.sort(prop, -1)
    s = np.abs(rng.normal(size=n)) + .1
    return o, base, prop, level, s


def test_never_breaches_any_truth():
    rng = np.random.default_rng(7)
    for trial in range(30):
        n, H, stride = 18, 6, int(rng.integers(1, 7))
        o, b, q, level, s = _random_series(rng, n, H, stride)
        for kind in ("noise", "extreme", "adversarial_missing"):
            truth_t = level + rng.normal(size=level.shape) * 2
            if kind == "extreme":
                truth_t = truth_t + rng.choice([-1e4, 0, 1e4], size=level.shape)
            if kind == "adversarial_missing":
                truth_t[rng.random(level.shape) < .3] = np.nan
            y = truth_t[o[:, None] + np.arange(H)]
            for mode in ("exact", "vintage", "separate", "w1"):
                for clock, delay in (("label", 0), ("label", 2), ("window", 0)):
                    a, lam, _ = certify(b, q, y, o, s, .05, mode, clock=clock, delay=delay)
                    count, worst = breaches(a, b, y, s, .05)
                    assert count == 0, (trial, kind, mode, clock, delay, worst)
                    assert np.all((lam >= 0) & (lam <= 1))
                    assert np.all(np.diff(a, axis=-1) >= -1e-9)


def test_exact_dominates_at_fixed_inventory_and_swap():
    taus = np.array([.5])
    b = np.array([[[0.], [0.]], [[1.], [0.]]])
    q = np.array([[[0.], [1.]], [[0.], [0.]]])
    o = np.array([0, 1])
    s = np.array([1., 0.])
    for future in (-1e6, -1., 0., .5, 1., 1e6, np.nan):
        y = np.array([[0., future], [future, 0.]])
        a, lam, _ = certify(b, q, y, o, s, .25, "exact", taus=taus)
        np.testing.assert_allclose(lam, [1., 1.], atol=1e-8)
        a, lam, _ = certify(b, q, y, o, s, .25, "separate", taus=taus)
        np.testing.assert_allclose(lam, [1., 0.], atol=1e-8)


def test_unsafe_controllers_can_breach():
    rng = np.random.default_rng(3)
    hit = {m: 0 for m in ("full", "myopic", "realized")}
    for trial in range(20):
        o, b, q, level, s = _random_series(rng, 30, 8, 2)
        y = (level + 30 * rng.normal(size=level.shape))[o[:, None] + np.arange(8)]
        for m in hit:
            a, _, _ = certify(b, q, y, o, s, .01, m)
            hit[m] += breaches(a, b, y, s, .01)[0] > 0
    assert hit["full"] > 0 and hit["myopic"] > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
