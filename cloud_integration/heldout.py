"""
E1: forecast accuracy on hours and streets that steered neither model, with every window kept.

Datasets (one window per approach and minute, stride 12 bins):
    general             the 36 test hours of the compact forecaster's training layouts
    <street>            15 hours of the controller without a forecast on each test street, recorded
                        by `campaign.py --stage record` (7 streets, 5 with turning traffic)
    miss20, far_dead    the reference arterial with faulty loops: inputs degraded, truth exact

Forecasters: the compact model, every trained E5 model that exists, the ridge model, the
non-learned forecasts, and the foundation model (fixed versions, 32-bit, mirrored, context 720
bins; mean and median point rule).

    python cloud_integration/heldout.py --pilot                 # reproduce two stored values first
    python cloud_integration/heldout.py [--sizes 5M 28M 123M 209M] [--datasets ...]

Output: results/campaign/heldout/<dataset>.npz with, per window, the truth and each forecaster's sum
over the next 10, 20 and 30 s and its mean absolute error per bin; for the compact model and the
123M mean also all 12 bins; for the foundation model also the CRPS and the 80% interval's coverage.
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _path in (os.path.dirname(SCRIPT_DIR), SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import campaign as c  # noqa: E402
from compare_forecasters import GENERAL_DATA, histories, load_windows, score  # noqa: E402

OUT = os.path.join(c.OUT_DIR, "heldout")
STRIDE, BATCH = 12, 128
KEEP_BINS = ("compact", "timestral-123M-far-mean")


def dataset(name: str):
    """-> true sequences, the sequences the forecasters read, window ends (sequence, bin), pooled lag, cluster per window"""
    import generalization_arterial as ga
    from network_sim import APPROACH_FEATURES
    from train_visu_arterial import best_lag
    if name == "general":
        seqs, ends, lag, _ = load_windows(GENERAL_DATA, "test", STRIDE)
        inputs, approaches = seqs, 16
    else:
        condition = ga.CONDITIONS[name]
        street = "base" if condition["sensors"] else name
        data = np.load(os.path.join(c.OUT_DIR, "features", f"{street}.npz"))
        assert [str(n) for n in data["feature_names"]] == list(APPROACH_FEATURES)
        features = data["features"]  # [15 hours, approaches, bins, F]
        approaches = features.shape[1]
        seqs = features.reshape(-1, *features.shape[2:])
        inputs = ga.degrade(seqs, condition["sensors"], np.random.default_rng(0)) if condition["sensors"] else seqs
        ts = np.arange(24, seqs.shape[1] - 12 + 1, STRIDE)
        ends = np.stack(np.meshgrid(np.arange(len(seqs)), ts, indexing="ij"), axis=-1).reshape(-1, 2)
        lag = best_lag(seqs)
    return seqs, inputs, ends, lag, ends[:, 0] // approaches


def summary(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """[W, 4]: forecast sums over the next 10, 20, 30 s and the mean absolute error per bin"""
    return np.stack([pred[:, :2].sum(1), pred[:, :4].sum(1), pred[:, :6].sum(1), np.abs(pred - y).mean(1)], 1).astype(np.float32)


def batched(predict, inputs, ends, length, batch):
    return np.concatenate([predict(histories(inputs, ends[i:i + batch], length)) for i in range(0, len(ends), batch)])


def probabilistic(q: np.ndarray, y: np.ndarray, levels: np.ndarray):
    """Per window: CRPS per bin from the quantiles (pinball loss over the levels) and the coverage of the 10-90% interval"""
    weights = np.diff(np.concatenate([[0.0], (levels[1:] + levels[:-1]) / 2, [1.0]]))
    diff = y[..., None] - q
    pinball = np.maximum(levels * diff, (levels - 1) * diff)
    low, high = q[..., np.argmin(abs(levels - 0.1))], q[..., np.argmin(abs(levels - 0.9))]
    return (2 * (pinball * weights).sum(-1)).mean(1).astype(np.float32), ((y >= low) & (y <= high)).mean(1).astype(np.float32)


def run_timestral(size, covariates, inputs, ends, y, device):
    from extra_forecasters import make_timestral
    f = make_timestral(size, covariates, device=device)
    levels = np.asarray(f.model.quantile_levels, dtype=np.float64)
    parts, start = [], time.time()
    for i in range(0, len(ends), BATCH):
        parts.append(f.quantiles(histories(inputs, ends[i:i + BATCH], 720)))
    q = np.concatenate(parts)
    out = {}
    for rule in ("mean", "median"):
        f.point = rule
        out[rule] = f.point_forecast(q)
    return out, probabilistic(q, y, levels), 1000 * (time.time() - start) / len(ends)


def evaluate(name: str, sizes, device: str):
    path = os.path.join(OUT, f"{name}.npz")
    have = dict(np.load(path)) if os.path.exists(path) else {}
    seqs, inputs, ends, lag, hours = dataset(name)
    y = np.stack([seqs[n, t:t + 12, 0] for n, t in ends]).astype(np.float32)
    have.update(ends=ends.astype(np.int32), hour=hours.astype(np.int32), truth=y.astype(np.float16))

    def keep(key, pred):
        have[key] = summary(pred, y)
        if key in KEEP_BINS:
            have[key + "|bins"] = pred.astype(np.float32)

    from forecasters import VisuArterialForecaster
    from extra_forecasters import Balance, Projection, Recent, Ridge, stock_forecast
    models = {"compact": c.MODEL_FILE}
    models.update({os.path.basename(p)[:-4]: p for p in sorted(glob.glob(os.path.join(c.MODEL_DIR, "*_s[0-9].pth")) + glob.glob(os.path.join(c.MODEL_DIR, "stored_*.pth")))})
    for key, file in models.items():
        if key in have or (name == "general" and "turns" in key):  # the general data lack the turning model's inputs
            continue
        keep(key, batched(VisuArterialForecaster(file).predict_batch, inputs, ends, 24, 8192))
    for f in (Projection(), Balance(), Recent(), Ridge(c.RIDGE_FILE)):
        keep(f.name, batched(f.predict_batch, inputs, ends, 24, 8192))
    total = np.cumsum(inputs[..., :2].astype(np.float64), axis=1)  # arrivals and upstream counts since the start
    n, t = ends[:, 0], ends[:, 1]
    keep("stock", stock_forecast(total[n, t - 1, 1], total[n, t - 1, 0], np.stack([inputs[i, k - 6:k, 0] for i, k in ends]).mean(1),
                                 np.maximum(1, np.ceil(inputs[n, t - 1, 7] / 5)).astype(int)))
    recent = batched(Recent().predict_batch, inputs, ends, 24, 8192)
    shift = recent.copy()
    shift[:, :lag] = np.stack([inputs[n, t - lag:t, 1] for n, t in ends])
    keep("pooled_shift", shift)
    keep("last_bin", np.repeat(np.stack([inputs[n, t - 1, 0] for n, t in ends])[:, None], 12, 1))
    have["pooled_lag"] = np.array(lag)
    for size, covariates in [(s, ("far",)) for s in sizes] + ([("28M", ())] if "28M" in sizes else []):
        key = f"timestral-{size}-{'far' if covariates else 'none'}"
        if key + "-mean" in have:
            continue
        points, (crps, coverage), ms = run_timestral(size, covariates, inputs, ends, y, device)
        for rule, pred in points.items():
            keep(f"{key}-{rule}", pred)
        have[key + "|crps"], have[key + "|coverage80"], have[key + "|ms"] = crps, coverage, np.array(ms)
        print(f"  {name}: {key} {ms:.2f} ms per window", flush=True)
        save(path, have)
    save(path, have)
    print(f"{name}: {len(ends):,} windows, {sum(v.ndim == 2 and v.shape[1] == 4 for v in have.values() if hasattr(v, 'ndim'))} forecasters", flush=True)


def save(path, arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def pilot(device: str) -> bool:
    """Two stored values must come out again: the 28M model on the validation hours and the compact model on the test hours"""
    from extra_forecasters import make_timestral
    from forecasters import VisuArterialForecaster
    seqs, ends, _, _ = load_windows(GENERAL_DATA, "val", 12)
    y = np.stack([seqs[n, t:t + 12, 0] for n, t in ends])
    f = make_timestral("28M", ("far",), 256, device=device)
    got = score(batched(f.predict_batch, seqs, ends, 256, BATCH), y)
    stored = {"per_bin": 0.6978498697280884, "next_10s": 0.8291497826576233, "next_20s": 1.2208465337753296, "next_30s": 1.629428505897522}
    ok = all(abs(got[k] - v) < 2e-3 for k, v in stored.items())
    print(f"28M, validation hours: {got} stored {stored} -> {'ok' if ok else 'DIFFERENT'}")
    seqs, ends, _, _ = load_windows(GENERAL_DATA, "test", 2)
    y = np.stack([seqs[n, t:t + 12, 0] for n, t in ends])
    got = score(batched(VisuArterialForecaster(c.MODEL_FILE).predict_batch, seqs, ends, 24, 8192), y)
    import torch
    stored = torch.load(c.MODEL_FILE, map_location="cpu", weights_only=False)["metrics"]["VISU"]
    same = abs(got["next_20s"] - stored["next_20s"]) < 1e-3
    print(f"compact, test hours: next 20 s {got['next_20s']:.5f} stored {stored['next_20s']:.5f} -> {'ok' if same else 'DIFFERENT'}", flush=True)
    return ok and same


def main(argv=None):
    parser = argparse.ArgumentParser(description="E1: accuracy on held-out hours and streets")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--sizes", nargs="*", default=["123M", "28M", "5M", "209M"])
    parser.add_argument("--datasets", nargs="+", default=["general"] + c.STREETS + c.FAULTS + c.TURNS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.pilot:
        ok = pilot(args.device)
        with open(os.path.join(c.OUT_DIR, "e1_pilot.json"), "w") as f:
            json.dump({"ok": ok}, f)
        sys.exit(0 if ok else 1)
    for name in args.datasets:
        evaluate(name, args.sizes, args.device)
    print("E1 FINISHED", flush=True)


if __name__ == "__main__":
    main()
