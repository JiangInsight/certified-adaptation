import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from paths import DATA

PUBLIC = DATA / "public"
RIVER = DATA / "river"
FILES = {"ETTh1": "ETTh1.csv", "ETTh2": "ETTh2.csv", "ETTm1": "ETTm1.csv", "ETTm2": "ETTm2.csv",
         "Weather": "weather.csv", "Electricity": "electricity.csv", "Solar-Energy": "solar_AL.txt"}
CHANNELS = {"ETTh1": 7, "ETTh2": 7, "ETTm1": 7, "ETTm2": 7, "Weather": 21, "Electricity": 321, "Solar-Energy": 137}
NAMES = tuple(FILES)
PUBLIC_CONTEXT = 96
MAX_LEAD = 24
MAX_TARGETS = 8
CLOCK = np.arange("2025-01-01T00", "2026-12-01T00", dtype="datetime64[h]")
TEST_START = np.datetime64("2026-01-01T00")
MISSING_AGE = 65535
NAT = np.datetime64("NaT", "ns")


def load_public(name):
    path = PUBLIC / FILES[name]
    if name == "Solar-Energy":
        frame = pd.read_csv(path, header=None, dtype=np.float32)
    else:
        columns = pd.read_csv(path, nrows=0).columns[1:].tolist()
        frame = pd.read_csv(path, usecols=columns, dtype=np.float32)
    columns = list(map(str, frame.columns))
    values = frame.to_numpy(copy=True)
    if values.shape[1] != CHANNELS[name]:
        raise ValueError(f"{path}: expected {CHANNELS[name]} channels")
    values[~np.isfinite(values)] = np.nan
    if name == "Weather":
        values[values <= -9990] = np.nan
    n = len(values)
    if name.startswith("ETT"):
        month = 30 * 24 * (4 if name.startswith("ETTm") else 1)
        train_end, test_start, end = 12 * month, 16 * month, 20 * month
    else:
        train_end, test_start, end = int(.7 * n), n - int(.2 * n), n
    if train_end // 2 < PUBLIC_CONTEXT or not train_end < test_start < end <= n:
        raise ValueError(f"{path}: series too short")
    return values[:end], columns, (train_end // 2, train_end, test_start, end)


def select_pairs(prefix, columns):
    targets = np.linspace(0, len(columns) - 1, min(len(columns), MAX_TARGETS), dtype=int)
    a = prefix.astype(float)
    mask = np.isfinite(a).astype(float)
    mean = np.nansum(a, axis=0) / np.maximum(1, mask.sum(0))
    z = np.where(mask, a - mean, 0.)
    z2 = z * z
    scores = []
    for lead in range(1, MAX_LEAD + 1):
        y, ym = z[lead:, targets], mask[lead:, targets]
        x, xm = z[:-lead], mask[:-lead]
        count = ym.T @ xm
        den = np.maximum(count, 1)
        sx, sy = ym.T @ x, y.T @ xm
        xx = ym.T @ z2[:-lead] - sx * sx / den
        yy = (y * y).T @ xm - sy * sy / den
        xy = y.T @ x - sx * sy / den
        ok = (count >= len(x) / 2) & (xx > 0) & (yy > 0)
        corr = np.divide(xy, np.sqrt(np.maximum(xx * yy, 0)), out=np.full_like(xx, np.nan), where=ok)
        corr[np.arange(len(targets)), targets] = np.nan
        scores.append(corr)
    scores = np.asarray(scores)
    pairs = []
    for i, j in enumerate(targets):
        r = scores[:, i]
        lead0, k = np.unravel_index(np.nanargmax(abs(r)), r.shape)
        lead = int(lead0 + 1)
        y, x = a[lead:, j], a[:-lead, k]
        ok = np.isfinite(x) & np.isfinite(y)
        signed_r = np.corrcoef(x[ok], y[ok])[0, 1]
        np.testing.assert_allclose(signed_r, r[lead0, k], rtol=1e-7, atol=1e-10)
        pairs.append(dict(target=int(j), source=int(k), target_name=columns[j], source_name=columns[k],
                          lead=lead, signed_r=float(signed_r), paired_observations=int(ok.sum())))
    return pairs


def public_selection(name):
    values, columns, bounds = load_public(name)
    digest = hashlib.sha256((PUBLIC / FILES[name]).read_bytes()).hexdigest()
    return dict(file=FILES[name], sha256=digest, bounds=list(bounds), columns=columns,
                pairs=select_pairs(values[:bounds[0]], columns))


def public_pairs():
    return json.loads((PUBLIC / "pairs.json").read_text(encoding="utf8"))


def river_pairs():
    return json.loads((RIVER / "pairs.json").read_text(encoding="utf8"))


def carry_forward(values, stamps):
    last = np.maximum.accumulate(np.where(np.isfinite(values), np.arange(len(values)), -1))
    known = last >= 0
    return np.where(known, values[last], np.nan), np.where(known, stamps[last], NAT)


def save_grids(path, gauges, raw, ss):
    t = CLOCK.astype("datetime64[s]")
    ss = np.asarray(ss).astype("datetime64[s]")
    observed = ~np.isnat(ss)
    if not np.array_equal(observed, np.isfinite(raw)):
        raise ValueError("observation times and values disagree")
    age = np.where(observed, (t - ss).astype(np.int64), MISSING_AGE)
    if (age < 0).any() or (age[observed] >= 3600).any():
        raise ValueError("observation outside its hourly slot")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t=CLOCK, gauge=np.asarray(gauges, dtype=str), raw=np.asarray(raw, np.float32),
                        ss_age=age.astype(np.uint16))


def read_grids(path=RIVER / "grids.npz"):
    with np.load(path) as z:
        if not np.array_equal(z["t"], CLOCK):
            raise ValueError(f"{path}: unexpected clock")
        gauges, raw, age = z["gauge"], z["raw"], z["ss_age"]
    t = CLOCK.astype("datetime64[ns]")
    ss = np.where(age == MISSING_AGE, NAT, t - age.astype("timedelta64[s]").astype("timedelta64[ns]"))
    return {str(g): (r, s) for g, r, s in zip(gauges, raw, ss)}


def load_grids(path=RIVER / "grids.npz"):
    grids = {}
    for gauge, (raw, ss) in read_grids(path).items():
        hist, hist_ss = carry_forward(raw, ss)
        grids[gauge] = dict(raw=raw.astype(float), ss=ss, hist=hist.astype(float), hist_ss=hist_ss)
    return grids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(PUBLIC / "pairs.json"))
    args = parser.parse_args()
    selection = {}
    for name in NAMES:
        selection[name] = public_selection(name)
        print(name, [(p["target"], p["source"], p["lead"]) for p in selection[name]["pairs"]], flush=True)
    with open(args.out, "w", encoding="utf8") as f:
        json.dump(selection, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
