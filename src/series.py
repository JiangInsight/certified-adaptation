import glob
from functools import lru_cache
from pathlib import Path

import numpy as np

from paths import RESULTS


@lru_cache(maxsize=None)
def constant_series():
    out = []
    for f in sorted(glob.glob(str(RESULTS / "certified_proposals_s4" / "*" / "*.npz"))):
        with np.load(f) as z:
            y = z["truth"]
        v = y[np.isfinite(y)]
        if v.size and v.max() == v.min():
            out.append(Path(f).stem)
    return tuple(out)
