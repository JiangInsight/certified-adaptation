import argparse
import functools

import numpy as np
import torch

from paths import RESULTS

LEVELS = (np.arange(1, 10) / 10).tolist()
HORIZON = 24
BOLT = ("amazon/chronos-bolt-small", "2680039ae7e6bede10e530821b4bb4c7f1e4f517")
MOIRAI = ("Salesforce/moirai-2.0-R-small", "30f43ff08c8494f4943ae1521e9d4e94a0fbb389")


def finish(blocks, n):
    v = np.concatenate(blocks)
    if v.shape != (n, HORIZON, len(LEVELS)) or not np.isfinite(v).all():
        raise ValueError("invalid forecast")
    return np.sort(v.astype(np.float64), axis=-1)


def load_bolt(device):
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(BOLT[0], revision=BOLT[1], device_map=device, torch_dtype=torch.float32)
    pipe.model.eval()
    if list(pipe.quantiles) != LEVELS:
        raise ValueError("unexpected quantile levels")
    return pipe


def bolt_forecast(pipe, x):
    out = []
    for start in range(0, len(x), 512):
        rows = torch.tensor(np.asarray(x[start:start + 512], np.float32))
        with torch.inference_mode():
            q, _ = pipe.predict_quantiles(rows, prediction_length=HORIZON, quantile_levels=LEVELS)
        out.append(q.cpu().numpy())
    return finish(out, len(x))


class Moirai:
    def __init__(self, device):
        from uni2ts.model.moirai2 import Moirai2Module
        self.module = Moirai2Module.from_pretrained(MOIRAI[0], revision=MOIRAI[1])
        self.device = device
        self.nets = {}

    def net(self, context):
        if context not in self.nets:
            from uni2ts.model.moirai2 import Moirai2Forecast
            net = Moirai2Forecast(module=self.module, prediction_length=HORIZON, context_length=context, target_dim=1,
                                  feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0).to(self.device).eval()
            if list(net.module.quantile_levels) != LEVELS:
                raise ValueError("unexpected quantile levels")
            self.nets[context] = net
        return self.nets[context]


def moirai_forecast(model, x):
    net = model.net(x.shape[1])
    out = []
    for start in range(0, len(x), 256):
        rows = x[start:start + 256]
        with torch.inference_mode():
            q = np.asarray(net.predict([v.astype(np.float32) for v in rows]))
        if q.shape != (len(rows), len(LEVELS), HORIZON):
            raise ValueError("invalid forecast")
        out.append(q.transpose(0, 2, 1))
    return finish(out, len(x))


def load_reference(name, device):
    if name == "bolt":
        return functools.partial(bolt_forecast, load_bolt(device))
    return functools.partial(moirai_forecast, Moirai(device))


def reference_panel(panel, run):
    data = dict(panel)
    for split in ("train", "test"):
        data[split + "_q2"] = data[split + "_q"]
        data[split + "_q"] = run(data[split + "_x"])
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("bolt", "moirai"), default="bolt")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    source = RESULTS / f"certified_overlap_s{args.stride}"
    target = RESULTS / f"certified_overlap_{args.model}_s{args.stride}"
    run = None
    for f in sorted(p for p in source.glob("*/*.npz") if not p.name.endswith(".tmp.npz")):
        path = target / f.parent.name / f.name
        if path.exists():
            continue
        run = run or load_reference(args.model, args.device)
        with np.load(f) as z:
            data = reference_panel(z, run)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(path)
        print(f.parent.name, f.stem, flush=True)


if __name__ == "__main__":
    main()
