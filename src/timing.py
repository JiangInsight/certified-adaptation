import os
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import pandas as pd

from paths import RESULTS
import fast
from certify_eval import self_score

SERIES = (("s4", "ETTh1/ETTh1_0"), ("s4", "Weather/Weather_0"), ("s4", "river/holdout_01103500"),
          ("s1", "ETTh1/ETTh1_0"))


def main(repeats=3):
    rows = []
    first = True
    for stride, name in SERIES:
        path = RESULTS / f"certified_proposals_{stride}" / f"{name}.npz"
        z = np.load(path)
        y, o, b, q = z["truth"], z["t"].astype(np.int64), z["frozen"], z["route_constant_adagrad"]
        s = self_score(b)
        if first:
            for mode in ("exact", "vintage", "separate", "w1", "myopic"):
                fast.certify(b[:50], q[:50], y[:50], o[:50], s[:50], .02, mode)
            first = False
        for delay in (0, 24):
            for mode in ("separate", "vintage", "w1", "exact"):
                ts = []
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    fast.certify(b, q, y, o, s, .02, mode, delay=delay)
                    ts.append(time.perf_counter() - t0)
                rows.append(dict(stride=stride, series=path.stem, n=len(b), delay=delay, mode=mode,
                                 ms_per_issue=1e3 * min(ts) / len(b), total_s=min(ts)))
                print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    (RESULTS / "certified_analysis_s4").mkdir(parents=True, exist_ok=True)
    d.to_csv(RESULTS / "certified_analysis_s4" / "timing.csv", index=False)
    print(d.pivot_table(index=["stride", "series", "delay"], columns="mode", values="ms_per_issue").round(3))


if __name__ == "__main__":
    main()
