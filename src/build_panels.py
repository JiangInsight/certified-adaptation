import argparse
import functools

import numpy as np
import torch

from data import CLOCK, NAMES, PUBLIC_CONTEXT, TEST_START, load_grids, load_public, public_pairs, river_pairs
from paths import RESULTS

CHRONOS2 = "amazon/chronos-2"
CHRONOS2_REVISION = "e19c427c73837c00b5e932da5fbfede2929677ce"
LEVELS = (np.arange(1, 10) / 10).tolist()
RIVER_CONTEXT = 168
RIVER_HORIZON = 24
MIN_ISSUES = 100
CHUNK = 512


@functools.cache
def load_chronos2(device):
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(CHRONOS2, revision=CHRONOS2_REVISION, device_map=device,
                                               torch_dtype=torch.float32)
    pipe.model.eval()
    if list(pipe.model.chronos_config.quantiles)[2:19:2] != LEVELS:
        raise ValueError("unexpected quantile levels")
    return pipe


def forecast(pipe, x, u, horizon, context, batch):
    out = []
    for start in range(0, len(x), CHUNK):
        rows = x[start:start + CHUNK]
        if u is None:
            inputs = [v.astype("f4") for v in rows]
        else:
            inputs = [dict(target=a.astype("f4"), past_covariates={"source": b.astype("f4")})
                      for a, b in zip(rows, u[start:start + CHUNK])]
        with torch.inference_mode():
            q, _ = pipe.predict_quantiles(inputs, prediction_length=horizon, context_length=context,
                                          quantile_levels=LEVELS, batch_size=batch, cross_learning=False)
        out.append(np.concatenate([v.cpu().numpy() for v in q]))
    v = np.concatenate(out)
    if v.shape != (len(x), horizon, len(LEVELS)) or not np.isfinite(v).all():
        raise ValueError("invalid forecast")
    return np.sort(v.astype(np.float64), axis=-1)


def add_forecasts(data, pipe, horizon, context):
    for split in ("train", "test"):
        data[split + "_q"] = forecast(pipe, data[split + "_x"], None, horizon, context, 64)
        data[split + "_c"] = forecast(pipe, data[split + "_x"], data[split + "_u"], horizon, context, 32)


def public_panel(values, pair, bounds, horizon, stride):
    half, train_end, test_start, end = bounds
    target, source = pair["target"], pair["source"]
    history = values[:, [target, source]]
    last = np.maximum.accumulate(np.where(np.isfinite(history), np.arange(end)[:, None], -1), axis=0)
    data = {}
    for split, lo, hi in (("train", half, train_end), ("test", test_start, end)):
        t = np.arange(lo, hi - horizon + 1, stride, dtype=np.int64)
        window = last[t[:, None] + np.arange(-PUBLIC_CONTEXT, 0)]
        if (window < 0).any():
            raise ValueError("history starts before the first observation")
        data[split + "_x"] = history[window[:, :, 0], 0]
        data[split + "_u"] = history[window[:, :, 1], 1]
        data[split + "_y"] = values[t[:, None] + np.arange(horizon), target]
        data[split + "_t"] = t
    return data


def river_origins(stride):
    test0 = int(np.searchsorted(CLOCK, TEST_START))
    return dict(train=np.arange(RIVER_CONTEXT, test0 - RIVER_HORIZON + 1, stride),
                test=np.arange(test0, len(CLOCK) - RIVER_HORIZON + 1, stride))


def river_split(down, up, origins):
    issue = CLOCK.astype("datetime64[ns]")[origins, None]
    window = origins[:, None] + np.arange(-RIVER_CONTEXT, 0)
    keep = np.ones(len(origins), bool)
    for grid in (down, up):
        keep &= np.isfinite(grid["hist"][window]).all(1) & (grid["hist_ss"][window] < issue).all(1)
    origins = origins[keep]
    window = origins[:, None] + np.arange(-RIVER_CONTEXT, 0)
    return dict(x=down["hist"][window], u=up["hist"][window],
                y=down["raw"][origins[:, None] + np.arange(RIVER_HORIZON)], t=origins.astype(np.int64))


def river_panel(down, up, stride):
    data = {}
    for split, origins in river_origins(stride).items():
        for key, value in river_split(down, up, origins).items():
            data[f"{split}_{key}"] = value
    return data


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def build_public(name, selection, folder, horizon, stride, device):
    values, columns, bounds = load_public(name)
    if list(bounds) != selection["bounds"] or columns != selection["columns"]:
        raise ValueError(f"{name}: data do not match pairs.json")
    for pair in selection["pairs"]:
        path = folder / name / f"{name}_{pair['target']}.npz"
        if path.exists():
            continue
        data = public_panel(values, pair, bounds, horizon, stride)
        add_forecasts(data, load_chronos2(device), horizon, PUBLIC_CONTEXT)
        save(path, data)
        print(path.stem, len(data["train_t"]), len(data["test_t"]), flush=True)


def build_river(folder, stride, device):
    grids = load_grids()
    for key, pair in river_pairs().items():
        path = folder / "river" / f"{key}.npz"
        if path.exists():
            continue
        data = river_panel(grids[pair["target"]], grids[pair["upstream"]], stride)
        if min(len(data["train_t"]), len(data["test_t"])) < MIN_ISSUES:
            print("skip", key, len(data["train_t"]), len(data["test_t"]), flush=True)
            continue
        add_forecasts(data, load_chronos2(device), RIVER_HORIZON, RIVER_CONTEXT)
        save(path, data)
        print(key, len(data["train_t"]), len(data["test_t"]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--names", nargs="+", choices=list(NAMES) + ["river"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    names = args.names or list(NAMES) + (["river"] if args.horizon == RIVER_HORIZON else [])
    if "river" in names and args.horizon != RIVER_HORIZON:
        parser.error(f"river panels use horizon {RIVER_HORIZON}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    family = "" if args.horizon == 24 else f"_h{args.horizon}"
    folder = RESULTS / f"certified_overlap{family}_s{args.stride}"
    selection = public_pairs()
    for name in names:
        if name == "river":
            build_river(folder, args.stride, args.device)
        else:
            build_public(name, selection[name], folder, args.horizon, args.stride, args.device)


if __name__ == "__main__":
    main()
