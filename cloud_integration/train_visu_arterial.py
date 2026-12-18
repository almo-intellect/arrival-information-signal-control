"""
Trains VISU for several lights: one transformer (src/model/architecture.py) shared by every
approach of every light. From an approach's last 2 minutes in 5 s bins (its own detectors
plus the upstream light's queue and green toward it) it forecasts the cars reaching its
stop-line zone in each of the next 12 bins (60 s).

Usage (from the project root, after generate_arterial_data.py):
    py -3.12 cloud_integration/train_visu_arterial.py        # uses the GPU if PyTorch has CUDA
    python  cloud_integration/train_visu_arterial.py --device cpu

By default it trains the general model (240 h on 48 layouts) into models/visu_arterial_general.pth.
The first model, trained on the demo's arterial only:
    py -3.12 cloud_integration/train_visu_arterial.py --data cloud_integration/training_data/visu_arterial.npz \
        --out cloud_integration/models/visu_arterial.pth

Fine-tuning an existing model on another network's data (keeps its input scaling):
    py -3.12 cloud_integration/train_visu_arterial.py --init cloud_integration/models/visu_arterial.pth \
        --data cloud_integration/training_data/visu_arterial_long.npz \
        --out cloud_integration/models/visu_arterial_long.pth --lr 3e-4 --samples 100000 --patience 3

The data file names its features (network_sim.APPROACH_FEATURES); --features picks the
model's inputs (default: all of them; files without names hold the first seven).

Runs are split 70/15/15 into training, validation (early stopping) and test runs.
Output: models/visu_arterial_general.pth (or --out)
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
for _path in (PROJECT_DIR, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from forecasters import ARTERIAL_MODEL_PATH, build_model  # noqa: E402

DATA_FILE = os.path.join(SCRIPT_DIR, "training_data", "visu_arterial_general.npz")
# Data files from before the travel_time feature have these columns and no names
LEGACY_FEATURES = ("arrivals", "far", "zone_cars", "zone_queue", "green", "upstream_queue", "upstream_green")
CONFIG = {
    "n_features": len(LEGACY_FEATURES),  # set from the chosen features
    "n_outputs": 1,
    "seq_length": 24,
    "pred_length": 12,
    "hidden_dim": 64,
    "num_layers": 2,
    "num_heads": 4,
    "dropout": 0.1,
    "max_seq_length": 64,
    "bin_seconds": 5,
}
TARGET_SCALE = 2.0
SEQ, PRED = CONFIG["seq_length"], CONFIG["pred_length"]


def all_starts(sequences: np.ndarray, stride: int = 1) -> np.ndarray:
    """(sequence, t) for every window: history [t-SEQ, t), future [t, t+PRED)"""
    n, length = sequences.shape[:2]
    ts = np.arange(SEQ, length - PRED + 1, stride)
    return np.stack(np.meshgrid(np.arange(n), ts, indexing="ij"), axis=-1).reshape(-1, 2)


def gather(sequences: torch.Tensor, starts: torch.Tensor):
    """Windows for (sequence, t) pairs: x [B, SEQ, F], y [B, PRED]"""
    n, t = starts[:, 0:1], starts[:, 1:2]
    x = sequences[n, t + torch.arange(-SEQ, 0, device=sequences.device)]
    y = sequences[n, t + torch.arange(0, PRED, device=sequences.device), 0]
    return x, y


def best_lag(train: np.ndarray) -> int:
    """Bins from the far detector to the advance detector (max correlation on training data)"""
    far, arrivals = train[..., 1].reshape(-1, train.shape[1]), train[..., 0].reshape(-1, train.shape[1])
    scores = [np.corrcoef(far[:, :-lag].ravel(), arrivals[:, lag:].ravel())[0, 1] for lag in range(1, 7)]
    return int(np.argmax(scores)) + 1


def evaluate(pred: np.ndarray, y: np.ndarray) -> dict:
    out = {"per_bin": np.abs(pred - y).mean(axis=0).round(4).tolist(), "all": float(np.abs(pred - y).mean())}
    for seconds in (10, 20, 30):
        k = seconds // CONFIG["bin_seconds"]
        out[f"next_{seconds}s"] = float(np.abs(pred[:, :k].sum(1) - y[:, :k].sum(1)).mean())
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the VISU arterial forecaster")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--samples", type=int, default=400_000, help="training windows per epoch")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data", default=DATA_FILE)
    parser.add_argument("--out", default=ARTERIAL_MODEL_PATH)
    parser.add_argument("--init", default=None, help="fine-tune this model instead of starting from scratch")
    parser.add_argument("--features", default=None,
                        help="comma-separated model inputs (default: all features in the data file)")
    parser.add_argument("--seed", type=int, default=0, help="random seed of the weights and the training windows")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)  # weights and training windows; the split of the hours below stays fixed
    rng = np.random.default_rng(0)
    device = torch.device(args.device)
    init = torch.load(args.init, map_location="cpu", weights_only=False) if args.init else None
    data = np.load(args.data)
    features = data["features"]  # [runs, approaches, bins, F]
    settings = json.loads(str(data["settings"]))
    names = [str(n) for n in data["feature_names"]] if "feature_names" in data.files \
        else list(LEGACY_FEATURES[:features.shape[-1]])
    if init is not None:
        inputs = list(init["feature_names"])
    else:
        inputs = args.features.split(",") if args.features else names
    cols = [names.index(name) for name in inputs]
    config = dict(init["config"]) if init is not None else dict(CONFIG, n_features=len(inputs))
    order = rng.permutation(len(features))
    n_hold = max(1, round(0.15 * len(features)))
    test_runs, val_runs, train_runs = order[:n_hold], order[n_hold:2 * n_hold], order[2 * n_hold:]

    def flat(runs):
        return features[runs].reshape(-1, features.shape[2], features.shape[3])

    train, val, test = flat(train_runs), flat(val_runs), flat(test_runs)
    if init is not None:  # the pretrained weights expect their own input scaling
        mean = np.asarray(init["feature_mean"], dtype=np.float32)
        std = np.asarray(init["feature_std"], dtype=np.float32)
    else:
        mean = train[..., cols].reshape(-1, len(cols)).mean(axis=0)
        std = np.maximum(train[..., cols].reshape(-1, len(cols)).std(axis=0), 1e-3)

    def to_device(seqs):
        """(raw sequences for targets, normalized model inputs)"""
        raw = torch.from_numpy(seqs.astype(np.float32)).to(device)
        scaled = torch.from_numpy(((seqs[..., cols] - mean) / std).astype(np.float32)).to(device)
        return raw, scaled

    raw_train, x_train = to_device(train)
    raw_val, x_val = to_device(val)
    train_starts = torch.from_numpy(all_starts(train)).to(device)
    val_starts = torch.from_numpy(all_starts(val, stride=3)).to(device)
    print(f"{len(features)} simulated hours ({features.shape[1]} approaches each): {len(train_runs)} train / "
          f"{len(val_runs)} validation / {len(test_runs)} test runs; {len(train_starts):,} training windows; "
          f"device {device}")
    print(f"Inputs: {', '.join(inputs)}")

    model = build_model(config).to(device)
    if init is not None:
        model.load_state_dict(init["model_state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    print(f"VISU transformer: {sum(p.numel() for p in model.parameters()):,} parameters"
          + (f", starting from {args.init}" if init is not None else ""))

    def batch(raw, scaled, starts):
        x, _ = gather(scaled, starts)
        _, y = gather(raw, starts)
        return x, y / TARGET_SCALE

    def validation_mae():
        model.eval()
        with torch.no_grad():
            errs = []
            for i in range(0, len(val_starts), 8192):
                x, y = batch(raw_val, x_val, val_starts[i:i + 8192])
                errs.append(torch.abs(model(x)[..., 0] - y).mean().item() * len(x))
        return sum(errs) / len(val_starts) * TARGET_SCALE

    def test_forecast(starts):
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(starts), 8192):
                s = torch.from_numpy(starts[i:i + 8192]).to(device)
                x, _ = batch(raw_test, x_test, s)
                preds.append(np.clip(model(x)[..., 0].cpu().numpy() * TARGET_SCALE, 0, None))
        return np.concatenate(preds)

    starts = all_starts(test, stride=2)
    raw_test = torch.from_numpy(test.astype(np.float32)).to(device)
    x_test = torch.from_numpy(((test[..., cols] - mean) / std).astype(np.float32)).to(device)
    before = test_forecast(starts) if init is not None else None

    best, best_state, stale, start = float("inf"), None, 0, time.time()
    if init is not None:  # fine-tuning must beat the model it starts from
        best, best_state = validation_mae(), {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"  before fine-tuning: validation MAE {best:.4f} cars/bin")
    for epoch in range(1, args.epochs + 1):
        model.train()
        pick = train_starts[torch.randint(len(train_starts), (args.samples,), device=device)]
        total = 0.0
        for i in range(0, args.samples, args.batch):
            x, y = batch(raw_train, x_train, pick[i:i + args.batch])
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(x)[..., 0], y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(x)
        val_mae = validation_mae()
        scheduler.step(val_mae)
        improved = val_mae < best - 1e-4
        if improved:
            best, best_state, stale = val_mae, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
        print(f"  epoch {epoch:2d}  train loss {total / args.samples:.4f}  validation MAE {val_mae:.4f} cars/bin"
              f"{'  *' if improved else ''}  ({time.time() - start:.0f} s)")
        if stale >= args.patience:
            break

    model.load_state_dict(best_state)
    visu = test_forecast(starts)
    y_test = np.stack([test[n, t:t + PRED, 0] for n, t in starts])

    lag = best_lag(train)
    hist_arr = np.stack([test[n, t - 6:t, 0] for n, t in starts])
    far = np.stack([test[n, t - lag:t, 1] for n, t in starts])
    shift = np.repeat(hist_arr.mean(axis=1, keepdims=True), PRED, axis=1)
    shift[:, :lag] = far
    baselines = {
        "VISU": visu,
        **({"VISU before fine-tuning": before} if before is not None else {}),
        f"upstream shift (lag {lag} bins)": shift,
        "recent average": np.repeat(hist_arr.mean(axis=1, keepdims=True), PRED, axis=1),
        "last bin": np.repeat(hist_arr[:, -1:], PRED, axis=1),
    }
    metrics = {name: evaluate(pred, y_test) for name, pred in baselines.items()}
    print(f"\nTest runs, mean absolute error (cars per approach):")
    print(f"{'forecast':<28}{'per 5 s bin':>12}{'next 10 s':>11}{'next 20 s':>11}{'next 30 s':>11}")
    for name, m in metrics.items():
        print(f"{name:<28}{m['all']:12.3f}{m['next_10s']:11.3f}{m['next_20s']:11.3f}{m['next_30s']:11.3f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "config": config,
        "feature_names": inputs,
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "target_scale": TARGET_SCALE,
        "metrics": metrics,
        "trained": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "epochs": epoch,
        "validation_mae": best,
        "fine_tuned_from": os.path.basename(args.init) if args.init else None,
        "data": {"file": os.path.basename(args.data), "runs": len(features), "train_runs": train_runs.tolist(),
                 "val_runs": val_runs.tolist(), "test_runs": test_runs.tolist(),
                 "controls": sorted({s["control"] for s in settings})},
    }, args.out)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
