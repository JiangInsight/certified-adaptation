import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fast
from certificate import charges, pinball, pooled_sup

INTERVAL = np.array([.1, .9])
ENSEMBLE = (np.arange(9) + .5) / 9
GRID = np.arange(-30, 30.001, .05)


def test_score_identities():
    rng = np.random.default_rng(3)
    for _ in range(500):
        x = np.sort(rng.normal(size=9) * rng.uniform(.1, 3))
        y = rng.normal() * 3
        crps = np.mean(np.abs(x - y)) - .5 * np.mean(np.abs(x[:, None] - x[None, :]))
        assert abs(crps - 2 * pinball(x, y, ENSEMBLE)) < 1e-12
        lo, hi = np.sort(rng.normal(size=2) * 2)
        iscore = (hi - lo) + 10 * max(lo - y, 0) + 10 * max(y - hi, 0)
        assert abs(iscore - 20 * pinball(np.array([lo, hi]), y, INTERVAL)) < 1e-12


def test_pooled_reserve_matches_grid():
    rng = np.random.default_rng(4)
    for taus in (INTERVAL, ENSEMBLE):
        K = len(taus)
        for _ in range(60):
            V = int(rng.integers(1, 5))
            b = np.sort(rng.normal(size=(V, K)) * 3, -1)
            a = np.sort(b + rng.normal(size=(V, K)), -1)
            ys = np.concatenate((GRID, a.ravel(), b.ravel()))[:, None]
            grid = (pinball(a[None], ys, taus) - pinball(b[None], ys, taus)).sum(1)
            assert abs(pooled_sup(a, b, taus) - max(0., grid.max()) * K) < 1e-9


def test_certified_never_violates():
    rng = np.random.default_rng(5)
    for taus, cols in ((INTERVAL, [0, 8]), (ENSEMBLE, list(range(9)))):
        for _ in range(40):
            n, H = 14, 6
            o = np.arange(n) * 2
            level = rng.normal(size=o[-1] + H).cumsum()
            b = np.sort(level[o[:, None] + np.arange(H)][..., None] + rng.normal(size=(n, H, 9)), -1)[..., cols]
            q = np.sort(b + rng.normal(size=(n, H, len(cols))) * rng.uniform(.2, 2), -1)
            truth = level + rng.normal(size=level.shape) * 2
            truth[rng.random(level.shape) < .1] = np.nan
            y = truth[o[:, None] + np.arange(H)]
            s = np.full(n, .3)
            for clock, delay in (("label", 0), ("label", 3), ("window", 0)):
                a, lam, _ = fast.certify(b, q, y, o, s, .05, "exact", clock=clock, delay=delay, taus=taus)
                assert np.all(np.cumsum(charges(a, b, y, taus)) <= .05 * np.cumsum(s) + 1e-9)
