"""
Forecast accuracy of VISU against Timestral (Mistral's pretrained time-series models, used
zero-shot) and the simple forecasts, all on the same windows of recorded hours.

Default data: the held-out test hours of the VISU general model (its checkpoint names them:
36 simulated hours on the training layouts, never used for training or tuning); --split val
takes its validation hours instead (for choosing Timestral's settings). --data with a
generalization features file (results/generalization_features_<street>.npz) scores every
run in it (the no-forecast optimizer's hours on that test street).

Usage (from the project root; Timestral is much faster on the GPU):
    py -3.12 cloud_integration/compare_forecasters.py --split val --sizes 28M --covariates none far all --contexts 24 256
    py -3.12 cloud_integration/compare_forecasters.py --sizes 5M 28M 123M 209M --covariates far --contexts 256

Scores: mean absolute error of the cars reaching the stop-line zone per 5 s bin, and summed
over the next 10 / 20 / 30 s (as in train_visu_arterial.py). VISU reads the last 2 minutes;
Timestral up to --contexts bins (NaN before the hour started). Results are cached in
results/forecaster_comparison.json, so a table can be built up run by run.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
for _path in (PROJECT_DIR, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from forecasters import ARTERIAL_MODEL_PATH, PRED_LENGTH, SEQ_LENGTH  # noqa: E402

GENERAL_DATA = os.path.join(SCRIPT_DIR, "training_data", "visu_arterial_general.npz")
CACHE_FILE = os.path.join(SCRIPT_DIR, "results", "forecaster_comparison.json")
COVARIATE_SETS = {
    "none": (),
    "far": ("far",),
    "upstream": ("far", "upstream_queue", "upstream_green"),
    "all": ("far", "zone_cars", "zone_queue", "green", "upstream_queue", "upstream_green"),
}


def aligned(features: np.ndarray, names) -> np.ndarray:
    """Recorded features [..., F] reordered to network_sim.APPROACH_FEATURES (missing columns 0)"""
    from network_sim import APPROACH_FEATURES
    out = np.zeros(features.shape[:-1] + (len(APPROACH_FEATURES),), dtype=np.float32)
    for j, name in enumerate(APPROACH_FEATURES):
        if name in names:
            out[..., j] = features[..., names.index(name)]
    return out


def load_windows(data: str, split: str, stride: int):
    """(sequences [N, bins, F], window ends [W, 2] as (sequence, t), lag for the shift forecast, label)"""
    from train_visu_arterial import best_lag
    raw = np.load(data)
    names = [str(n) for n in raw["feature_names"]]
    features = aligned(raw["features"], names)  # [runs, approaches, bins, F]
    if os.path.abspath(data) == os.path.abspath(GENERAL_DATA):
        import torch
        held = torch.load(ARTERIAL_MODEL_PATH, map_location="cpu", weights_only=False)["data"]
        runs = np.asarray(held[f"{split}_runs"])
        lag = best_lag(features[np.asarray(held["train_runs"])].reshape(-1, features.shape[2], features.shape[3]))
        label = f"general layouts, {split} hours"
    else:
        runs = np.arange(len(features))
        lag = best_lag(features.reshape(-1, features.shape[2], features.shape[3]))  # calibrated per street
        label = os.path.basename(data).replace("generalization_features_", "").replace(".npz", "")
    seqs = features[runs].reshape(-1, features.shape[2], features.shape[3])
    ts = np.arange(SEQ_LENGTH, seqs.shape[1] - PRED_LENGTH + 1, stride)
    ends = np.stack(np.meshgrid(np.arange(len(seqs)), ts, indexing="ij"), axis=-1).reshape(-1, 2)
    return seqs, ends, lag, f"{label} ({len(runs)} h)"


def histories(seqs: np.ndarray, ends: np.ndarray, length: int) -> np.ndarray:
    """[W, length, F] windows ending at each t; NaN before the hour started"""
    out = np.full((len(ends), length, seqs.shape[-1]), np.nan, dtype=np.float32)
    for i, (n, t) in enumerate(ends):
        take = min(length, t)
        out[i, length - take:] = seqs[n, t - take:t]
    return out


def score(pred: np.ndarray, y: np.ndarray) -> dict:
    out = {"per_bin": float(np.abs(pred - y).mean())}
    for seconds in (10, 20, 30):
        k = seconds // 5
        out[f"next_{seconds}s"] = float(np.abs(pred[:, :k].sum(1) - y[:, :k].sum(1)).mean())
    return out


def simple_forecasts(seqs, ends, lag):
    recent = np.stack([seqs[n, t - 6:t, 0] for n, t in ends]).mean(axis=1, keepdims=True).repeat(PRED_LENGTH, 1)
    shift = recent.copy()
    shift[:, :lag] = np.stack([seqs[n, t - lag:t, 1] for n, t in ends])
    return {f"far loop shifted by the travel time (lag {lag} bins)": shift, "recent average": recent}


def run_timestral(seqs, ends, size, covariates, context, device, batch, symmetric):
    from forecasters import TimestralForecaster
    model = TimestralForecaster(size, COVARIATE_SETS[covariates], context, device=device, symmetric=symmetric)
    start, quantiles = time.time(), []
    for i in range(0, len(ends), batch):
        quantiles.append(model.quantiles(histories(seqs, ends[i:i + batch], context)))
        if (i // batch) % 20 == 0:
            print(f"    {min(i + batch, len(ends)):,}/{len(ends):,} windows ({time.time() - start:.0f} s)", flush=True)
    q = np.concatenate(quantiles)
    seconds = time.time() - start
    model.point = "mean"
    mean = model.point_forecast(q)
    model.point = "median"
    median = model.point_forecast(q)
    return mean, median, seconds / len(ends) * 1000


def main(argv=None):
    parser = argparse.ArgumentParser(description="Forecast accuracy: VISU vs Timestral vs simple forecasts")
    parser.add_argument("--data", default=GENERAL_DATA)
    parser.add_argument("--split", choices=("test", "val"), default="test", help="held-out hours of the general data")
    parser.add_argument("--stride", type=int, default=6, help="one window every N bins (6 = every 30 s)")
    parser.add_argument("--sizes", nargs="*", default=["28M"], help="Timestral sizes: 5M 28M 123M 209M")
    parser.add_argument("--covariates", nargs="*", default=["far"], choices=list(COVARIATE_SETS))
    parser.add_argument("--contexts", type=int, nargs="*", default=[256], help="bins of history for Timestral")
    parser.add_argument("--no-symmetric", action="store_true", help="skip Timestral's mirrored second pass")
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args(argv)

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    seqs, ends, lag, label = load_windows(args.data, args.split, args.stride)
    y = np.stack([seqs[n, t:t + PRED_LENGTH, 0] for n, t in ends])
    cache = json.load(open(CACHE_FILE)) if os.path.exists(CACHE_FILE) else {}
    prefix = f"{os.path.basename(args.data)}|{args.split}|stride{args.stride}"
    print(f"{label}: {len(ends):,} windows (one every {args.stride * 5} s); Timestral on {device}")

    rows = {}
    from forecasters import VisuArterialForecaster
    visu = VisuArterialForecaster()
    pred = np.concatenate([visu.predict_batch(histories(seqs, ends[i:i + 8192], SEQ_LENGTH))
                           for i in range(0, len(ends), 8192)])
    rows["VISU (general model, 2 min of history)"] = score(pred, y)
    for name, pred in simple_forecasts(seqs, ends, lag).items():
        rows[name] = score(pred, y)
    for size in args.sizes:
        for cov in args.covariates:
            for context in args.contexts:
                tag = f"timestral-{size}|{cov}|{context}" + ("|nosym" if args.no_symmetric else "")
                key = f"{prefix}|{tag}"
                if key not in cache:
                    print(f"  Timestral {size}, covariates {cov}, {context} bins of history...", flush=True)
                    mean, median, ms = run_timestral(seqs, ends, size, cov, context, device, args.batch,
                                                     not args.no_symmetric)
                    cache[key] = {"mean": score(mean, y), "median": score(median, y), "ms_per_window": ms,
                                  "device": device}
                    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
                    with open(CACHE_FILE, "w") as f:
                        json.dump(cache, f, indent=1, sort_keys=True)
                entry = cache[key]
                name = f"Timestral {size}, {cov}, {context} bins" + (", no mirror" if args.no_symmetric else "")
                rows[name + " (mean)"] = entry["mean"]
                rows[name + " (median)"] = entry["median"]

    print(f"\nMean absolute error, cars per approach ({label}):")
    print(f"{'forecast':<58}{'per 5 s bin':>12}{'next 10 s':>11}{'next 20 s':>11}{'next 30 s':>11}")
    for name, m in rows.items():
        print(f"{name:<58}{m['per_bin']:12.3f}{m['next_10s']:11.3f}{m['next_20s']:11.3f}{m['next_30s']:11.3f}")


if __name__ == "__main__":
    main()
