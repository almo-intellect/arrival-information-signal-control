"""
Ridge regression on the compact forecaster's inputs: the simple learned forecast of campaign A.

Same data, same split and same inputs as models/visu_arterial_general.pth (the run numbers of the
split are read from that file): the last 24 bins of 8 standardised features -> the next 12 bins.
The penalty is chosen on the validation hours by the error over the next 20 s; the test hours are
only scored. Writes results/campaign/ridge.npz and ridge.json.

    python cloud_integration/fit_ridge.py
"""

import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _path in (os.path.dirname(SCRIPT_DIR), SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from train_visu_arterial import PRED, SEQ, all_starts, evaluate  # noqa: E402

DATA = os.path.join(SCRIPT_DIR, "training_data", "visu_arterial_general.npz")
MODEL = os.path.join(SCRIPT_DIR, "models", "visu_arterial_general.pth")
OUT = os.path.join(SCRIPT_DIR, "results", "campaign")
PENALTIES = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5]
CHUNK = 40_000


def windows(sequences, inputs, starts):
    """Flattened inputs [N, SEQ * F] and targets [N, PRED] of the given (sequence, bin) origins"""
    n, t = starts[:, 0:1], starts[:, 1:2]
    x = inputs[n, t + np.arange(-SEQ, 0)].reshape(len(starts), -1)
    return x, sequences[n, t + np.arange(PRED), 0]


def main():
    import torch
    checkpoint = torch.load(MODEL, map_location="cpu", weights_only=False)
    data = np.load(DATA)
    names = [str(n) for n in data["feature_names"]]
    inputs = list(checkpoint["feature_names"])
    cols = [names.index(n) for n in inputs]
    mean, std = np.asarray(checkpoint["feature_mean"], float), np.asarray(checkpoint["feature_std"], float)
    features = data["features"].astype(np.float64)

    def part(runs):
        seqs = features[checkpoint["data"][runs]].reshape(-1, features.shape[2], features.shape[3])
        return seqs, (seqs[..., cols] - mean) / std

    train, x_train = part("train_runs")
    starts = all_starts(train)
    size = SEQ * len(cols)
    xtx, xty, sx, sy, count = np.zeros((size, size)), np.zeros((size, PRED)), np.zeros(size), np.zeros(PRED), 0
    for i in range(0, len(starts), CHUNK):
        x, y = windows(train, x_train, starts[i:i + CHUNK])
        xtx += x.T @ x
        xty += x.T @ y
        sx, sy, count = sx + x.sum(0), sy + y.sum(0), count + len(x)
    mx, my = sx / count, sy / count
    a, b = xtx - count * np.outer(mx, mx), xty - count * np.outer(mx, my)  # centred: the intercept is not penalised

    def score(coef, intercept, sequences, scaled, origins):
        pred, true = [], []
        for i in range(0, len(origins), CHUNK):
            x, y = windows(sequences, scaled, origins[i:i + CHUNK])
            pred.append(np.clip(x @ coef + intercept, 0.0, None))
            true.append(y)
        return evaluate(np.concatenate(pred), np.concatenate(true))

    val, x_val = part("val_runs")
    tried, best = {}, None
    for penalty in PENALTIES:
        coef = np.linalg.solve(a + penalty * np.eye(size), b)
        error = score(coef, my - mx @ coef, val, x_val, all_starts(val, stride=3))["next_20s"]
        tried[penalty] = error
        if best is None or error < best[0]:
            best = (error, penalty, coef, my - mx @ coef)
    _, penalty, coef, intercept = best
    test, x_test = part("test_runs")
    metrics = score(coef, intercept, test, x_test, all_starts(test, stride=2))
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "ridge.npz"), coef=coef, intercept=intercept, mean=mean, std=std,
             feature_names=np.array(inputs))
    with open(os.path.join(OUT, "ridge.json"), "w") as f:
        json.dump({"training_windows": count, "penalty": penalty, "validation_next_20s": tried, "test": metrics,
                   "compact_forecaster_test": checkpoint["metrics"]["VISU"]}, f, indent=1)
    print(f"{count:,} training windows; penalty {penalty:g}; test error next 20 s {metrics['next_20s']:.4f} "
          f"(compact forecaster {checkpoint['metrics']['VISU']['next_20s']:.4f})")


if __name__ == "__main__":
    main()
