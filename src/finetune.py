import pyarrow.dataset
import argparse
import json
import tempfile

import numpy as np
import torch

from build_panels import NAMES, forecast, load_chronos2, save
from paths import RESULTS

RECIPES = {"full": dict(finetune_mode="full", learning_rate=1e-6),
           "lora": dict(finetune_mode="lora", learning_rate=1e-5)}
STEPS, BATCH, MICRO, SEED = 1000, 256, 64, 0
PREDICT_CONTEXT = 96


def panel_files(name, stride):
    folder = RESULTS / f"certified_overlap_s{stride}" / name
    return sorted((p for p in folder.glob("*.npz") if not p.name.endswith(".tmp.npz")), key=lambda p: p.name)


def training_windows(xs, ys):
    return [np.concatenate((a, b)).astype("f4") for x, y in zip(xs, ys) for a, b in zip(x, y) if np.isfinite(b).any()]


def tune(base, windows, context, horizon, mode, workdir):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    tuned = base.fit(windows, prediction_length=horizon, context_length=context, min_past=context, num_steps=STEPS,
                     batch_size=MICRO, gradient_accumulation_steps=BATCH // MICRO, output_dir=workdir,
                     remove_printer_callback=True, seed=SEED, disable_tqdm=True, logging_steps=STEPS, **RECIPES[mode])
    tuned.model.eval()
    return tuned


def finetune_dataset(name, mode, stride, device):
    files = panel_files(name, stride)
    folder = RESULTS / f"certified_finetune_s{stride}" / name
    panels = [np.load(p) for p in files]
    xs = [z["train_x"].astype(float) for z in panels]
    ys = [z["train_y"].astype(float) for z in panels]
    windows = training_windows(xs, ys)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workdir:
        tuned = tune(load_chronos2(device), windows, xs[0].shape[1], ys[0].shape[1], mode, workdir)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for path, z in zip(files, panels):
        target = folder / path.name
        data = dict(np.load(target)) if target.exists() else {}
        data[f"test_ft_{mode}"] = forecast(tuned, z["test_x"], None, ys[0].shape[1], PREDICT_CONTEXT, 64)
        save(target, data)
    (folder / f"complete_{mode}.json").write_text(json.dumps(dict(series=len(files), train_windows=len(windows))))
    print(name, mode, len(files), "series", len(windows), "windows", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--modes", nargs="+", choices=tuple(RECIPES), default=list(RECIPES))
    parser.add_argument("--names", nargs="+", choices=list(NAMES) + ["river"], default=list(NAMES) + ["river"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    for name in args.names:
        for mode in args.modes:
            if not (RESULTS / f"certified_finetune_s{args.stride}" / name / f"complete_{mode}.json").exists():
                finetune_dataset(name, mode, args.stride, args.device)


if __name__ == "__main__":
    main()
