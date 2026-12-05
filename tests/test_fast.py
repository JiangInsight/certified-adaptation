import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import certificate as ref
import fast
from test_certificate import _random_series

def test_equal():
    rng = np.random.default_rng(11)
    worst = 0.
    for trial in range(25):
        n, H, stride = 22, int(rng.integers(3, 8)), int(rng.integers(1, 6))
        o, b, q, level, s = _random_series(rng, n, H, stride)
        truth = level + rng.normal(size=level.shape) * 3
        truth[rng.random(level.shape) < .15] = np.nan
        y = truth[o[:, None] + np.arange(H)]
        for mode in ("exact", "vintage", "separate", "w1", "full", "myopic", "realized"):
            for clock, delay in (("label", 0), ("label", 3), ("window", 0), ("window", 2)):
                for alpha in (.01, .1):
                    a1, l1, d1 = ref.certify(b, q, y, o, s, alpha, mode, clock=clock, delay=delay)
                    a2, l2, d2 = fast.certify(b, q, y, o, s, alpha, mode, clock=clock, delay=delay)
                    gap = np.max(np.abs(l1 - l2))
                    worst = max(worst, gap)
                    assert gap < 1e-8, (trial, mode, clock, delay, alpha, gap)
                    np.testing.assert_allclose(d1["realized"], d2["realized"], atol=1e-9)
                    if mode in ref.SAFE:
                        assert ref.breaches(a2, b, y, s, alpha)[0] == 0
    print("max lambda gap", worst)

def test_speed():
    rng = np.random.default_rng(5)
    o, b, q, level, s = _random_series(rng, 700, 24, 4)
    y = (level + rng.normal(size=level.shape))[o[:, None] + np.arange(24)]
    fast.certify(b[:30], q[:30], y[:30], o[:30], s[:30], .02)
    for mode in ("exact", "separate", "w1", "vintage"):
        t = time.perf_counter(); fast.certify(b, q, y, o, s, .02, mode); print(mode, "700 issues stride4 H24:", round(time.perf_counter() - t, 3), "s")

if __name__ == "__main__":
    test_equal(); print("ok equal"); test_speed()
