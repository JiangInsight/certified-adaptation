import argparse
import json
import os
import traceback
from multiprocessing import Pool
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.linalg import solve

from paths import RESULTS

LEVELS = np.arange(1, 10) / 10
ARMS = ("target", "joint", "local")
EXPERTS = ("frozen", "target", "joint", "local", "covariate")
CONTEXTS = ("constant", "joint", "discrepancy")
RULES = ("adagrad", "sgd")


def ridge(x, y, query):
    mu = x.mean(0)
    sd = x.std(0)
    keep = sd > 1e-10 * np.maximum(1, abs(mu))
    if not keep.any():
        return np.broadcast_to(y.mean(0), (len(query),)).copy()
    a = (x[:, keep] - mu[keep]) / sd[keep]
    b = (query[:, keep] - mu[keep]) / sd[keep]
    m = y.mean(0)
    gram = a.T @ a
    gram.flat[::len(gram) + 1] += .1 * len(a)
    return m + b @ solve(gram, a.T @ (y - m), assume_a="pos", check_finite=False)


def correction_features(x, u, q, arm, sy, su):
    origin = x[:, -1:]
    common = np.column_stack(((x[:, -48:] - origin) / sy, (q[..., 4] - origin) / sy, (q[..., -1] - q[..., 0]) / sy))
    source = u / su
    if arm == "local":
        history = x / sy
        hc = history - history.mean(1, keepdims=True)
        sc = source - source.mean(1, keepdims=True)
        slope = np.sum(hc * sc, 1) / np.maximum(np.sum(hc * hc, 1), 1e-12)
        source = source - slope[:, None] * history
    extra = source[:, -48:] - source[:, -1:]
    if arm == "target":
        extra = np.zeros_like(extra)
    return np.column_stack((common, extra))


def correction(features, q, y, fit, query, sy):
    out = np.zeros((len(query), y.shape[1]))
    for h in range(y.shape[1]):
        ids = fit[np.isfinite(y[fit, h])]
        if len(ids) < 12:
            continue
        out[:, h] = sy * ridge(features[ids], (y[ids, h] - q[ids, h, 4]) / sy, features[query])
    return out


def validated_shrink(q, y, shift):
    ok = np.isfinite(y)
    a = q[ok] - y[ok][:, None]
    h = shift[ok][:, None]

    def slope(c):
        return (h * ((a + c * h >= 0).astype(float) - LEVELS)).sum()

    if slope(0) >= 0:
        return 0.
    if slope(1) < 0:
        return 1.
    lo, hi = 0., 1.
    for _ in range(24):
        mid = (lo + hi) / 2
        if slope(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def blend_weight(q, p, y):
    ok = np.isfinite(y)
    delta = (p - q)[ok]
    a = (q - y[..., None])[ok]

    def slope(w):
        return float(np.sum(delta * ((a + w * delta >= 0) - LEVELS)))

    if slope(0) >= 0:
        return 0.
    if slope(1) <= 0:
        return 1.
    lo, hi = 0., 1.
    for _ in range(32):
        mid = (lo + hi) / 2
        if slope(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def online_blend(q, p, y, t, sy, initial):
    n, H = y.shape
    delta = p - q
    out = np.empty_like(q)
    used = np.zeros(n)
    w = initial
    j = count = 0
    for i in range(n):
        while j < i and t[j] + H <= t[i]:
            ok = np.isfinite(y[j])
            if ok.any():
                issued = q[j] + used[j] * delta[j]
                grad = np.mean(delta[j, ok] / sy * ((issued[ok] >= y[j, ok, None]) - LEVELS))
                count += 1
                w = float(np.clip(w - .5 / np.sqrt(count) * np.clip(grad, -1, 1), 0, 1))
            j += 1
        used[i] = w
        out[i] = q[i] + w * delta[i]
    return out


def router_features(te, bank, sy, su):
    n, H = te["y"].shape
    x, u, q = te["x"], te["u"], bank[:, 0]
    ix = np.linspace(0, x.shape[1] - 1, 8, dtype=int)
    history = np.tanh((x[:, ix] - x[:, -1:]) / sy)
    source = np.tanh((u[:, ix] - u[:, -1:]) / su)
    delta = np.tanh((bank[:, :, :, 4] - q[:, None, :, 4]) / sy).transpose(0, 2, 1)
    mean = np.tanh((q[:, :, 4] - x[:, -1:]) / sy)[..., None]
    width = np.tanh((q[:, :, -1] - q[:, :, 0]) / sy)[..., None]
    lead = np.broadcast_to(np.linspace(0, 1, H)[None, :, None], (n, H, 1))
    one = np.ones((n, H, 1))
    zero = np.zeros((n, H, 8))
    tail = (mean, width, lead, lead * lead)
    joint = np.concatenate((one, np.broadcast_to(history[:, None], (n, H, 8)),
                            np.broadcast_to(source[:, None], (n, H, 8)), delta, *tail), -1)
    discrepancy = np.concatenate((one, zero, zero, delta, *tail), -1)
    constant = np.zeros_like(joint)
    constant[..., 0] = 1
    return {"constant": constant, "joint": joint, "discrepancy": discrepancy}


def route(bank, y, t, features, unit, rule):
    n, K, H, _ = bank.shape
    theta = np.zeros((features.shape[-1], K))
    accum = np.zeros_like(theta)
    weights = np.zeros((n, H, K))
    pred = np.zeros((n, H, 9))
    j = count = 0
    for i in range(n):
        while j < i and t[j] + H <= t[i]:
            ok = np.isfinite(y[j])
            if ok.any():
                sub = (pred[j, ok] >= y[j, ok, None]) - LEVELS
                centered = bank[j][:, ok] - bank[j][0, ok][None]
                gp = np.mean(centered * sub[None], axis=-1).T / unit
                w = weights[j, ok]
                gz = w * (gp - np.sum(w * gp, axis=1, keepdims=True))
                grad = features[j, ok].T @ gz / ok.sum()
                norm = np.linalg.norm(grad)
                if norm > 1:
                    grad /= norm
                count += 1
                if rule == "sgd":
                    theta -= .5 / np.sqrt(count) * grad
                else:
                    accum += grad * grad
                    theta -= .5 * grad / np.sqrt(accum + 1e-8)
            j += 1
        logits = features[i] @ theta
        logits -= logits.max(1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(1, keepdims=True)
        weights[i] = w
        pred[i] = np.einsum("hk,khq->hq", w, bank[i])
    return pred


def pinball(q, y):
    ok = np.isfinite(y)
    e = y[ok, None] - q[ok]
    return float(np.maximum(LEVELS * e, (LEVELS - 1) * e).mean())


def simplex(v):
    s = np.sort(v)[::-1]
    a = (np.cumsum(s) - 1) / np.arange(1, len(s) + 1)
    rho = np.flatnonzero(s > a)[-1]
    return np.maximum(v - a[rho], 0)


def flat(bank, y, t, unit):
    n, K, H, _ = bank.shape
    w = np.full(K, 1 / K)
    out = np.zeros((n, H, 9))
    j = count = 0
    for i in range(n):
        while j < i and t[j] + H <= t[i]:
            ok = np.isfinite(y[j])
            if ok.any():
                count += 1
                mix = np.einsum("k,khq->hq", w, bank[j])
                grad = (bank[j][:, ok] * ((mix[ok] >= y[j, ok, None]).astype(float) - LEVELS)[None]).mean((1, 2)) / unit
                grad -= grad.mean()
                norm = np.linalg.norm(grad)
                if norm > 1:
                    grad /= norm
                w = simplex(w - .5 / np.sqrt(count) * grad)
            j += 1
        out[i] = np.einsum("k,khq->hq", w, bank[i])
    return out


def build(path, out):
    target = out / path.parent.name / path.name
    if target.exists():
        return str(target), "exists"
    z = np.load(path)
    tr = {k: z["train_" + k] for k in ("x", "u", "q", "y", "t")}
    te = {k: z["test_" + k] for k in ("x", "u", "q", "y", "t")}
    n, H = tr["y"].shape
    x = np.concatenate((tr["x"], te["x"])).astype(float)
    u = np.concatenate((tr["u"], te["u"])).astype(float)
    q = np.sort(np.concatenate((tr["q"], te["q"])).astype(float), axis=-1)
    t = np.concatenate((tr["t"], te["t"]))
    y = np.concatenate((tr["y"], np.full((len(te["t"]), H), np.nan)))
    sy = max(float(np.nanmean(abs(tr["y"] - tr["x"][:, -1:]))), .01 * np.std(tr["x"]), 1e-10)
    su = max(float(np.std(tr["u"])), .01 * np.mean(abs(tr["u"])), 1e-10)
    cut = int(n * .75)
    val = np.arange(cut, n)
    fit = np.flatnonzero((np.arange(len(t)) < cut) & (t + H <= t[cut] - x.shape[1]))
    pred = {"frozen": q[n:]}
    alpha = {}
    for arm in ARMS:
        features = correction_features(x, u, q, arm, sy, su)
        alpha[arm] = float(validated_shrink(q[val], y[val], correction(features, q, y, fit, val, sy)))
        shift = correction(features, q, y, np.arange(n), np.arange(n, len(x)), sy)
        pred[arm] = q[n:] + alpha[arm] * shift[..., None]
        pred[arm + "_raw"] = q[n:] + shift[..., None]
    c_tr = np.sort(z["train_c"].astype(float), -1)
    c_te = np.sort(z["test_c"].astype(float), -1)
    pred["covariate"] = c_te
    if "test_q2" in z.files:
        pred["upgrade"] = np.sort(z["test_q2"].astype(float), -1)
    a = blend_weight(tr["q"][cut:].astype(float), c_tr[cut:], tr["y"][cut:])
    pred["covariate_online"] = online_blend(q[n:], c_te, te["y"], te["t"], sy, a)
    bank = np.stack([pred[k] for k in EXPERTS], axis=1)
    contexts = router_features(te, bank, sy, su)
    for ctx in CONTEXTS:
        for rule in RULES:
            pred[f"route_{ctx}_{rule}"] = route(bank, te["y"], te["t"], contexts[ctx], sy, rule)
    unit = max(pinball(tr["q"].astype(float), tr["y"]), 1e-6 * np.nanmean(abs(tr["y"])), 1e-12)
    pred["flat"] = flat(bank, te["y"], te["t"], unit)
    for k, v in pred.items():
        v = np.sort(v, axis=-1)
        assert np.isfinite(v).all(), k
        pred[k] = v
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, truth=te["y"], t=te["t"], x_last=te["x"][:, -1], **pred)
    tmp.replace(target)
    meta = dict(alpha=alpha, covariate_alpha=float(a), sy=sy, train_issues=int(n), test_issues=int(len(te["t"])))
    target.with_suffix(".json").write_text(json.dumps(meta))
    return str(target), "built"


def safe_build(job):
    try:
        return build(*job)
    except Exception:
        return str(job[0]), traceback.format_exc()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--panel", default="")
    args = parser.parse_args()
    source = RESULTS / f"certified_overlap{args.panel}_s{args.stride}"
    out = RESULTS / f"certified_proposals{args.panel}_s{args.stride}"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in source.glob("*/*.npz") if not p.name.endswith(".tmp.npz"))
    with Pool(args.workers) as pool:
        for path, status in pool.imap_unordered(safe_build, [(p, out) for p in files]):
            print(Path(path).name, status if len(status) < 20 else "\n" + status, flush=True)


if __name__ == "__main__":
    main()
