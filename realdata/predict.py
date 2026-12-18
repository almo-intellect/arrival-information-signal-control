"""
Every forecaster of PROTOCOL.md on the CityArtery windows (rented machine). Reuses the held-out evaluation's
functions (cloud_integration/heldout.py, compare_forecasters.histories) from a private copy of the code.

    python -I predict.py /workspace/cityartery/work /workspace/cityartery/code [--device cuda] [--skip-timestral]

Writes work/predictions.npz: ends (sequence, origin bin), truth [W, 12], per forecaster the forecast [W, 12],
for Timestral also CRPS and 80% coverage per window; and the same for the 50 km/h travel-time features
('alt|' prefix, forecasters that read travel_time only).
"""

import argparse
import glob
import os
import sys
import time

import numpy as np

SEQ, PRED = 24, 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("code")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-timestral", action="store_true")
    ap.add_argument("--only-timestral", action="store_true")
    args = ap.parse_args()
    ci = os.path.join(args.code, "cloud_integration")
    for p in (args.code, ci):
        sys.path.insert(0, p)
    import torch
    torch.set_num_threads(16)
    from network_sim import APPROACH_FEATURES
    import heldout
    from forecasters import VisuArterialForecaster
    from extra_forecasters import Projection, Recent, Ridge

    data = np.load(os.path.join(args.work, "features.npz"))
    assert [str(n) for n in data["feature_names"]] == list(APPROACH_FEATURES), "feature order differs from the simulator's"
    seqs, lengths = data["features"], data["lengths"]
    ends = np.array([(i, t) for i in range(len(seqs)) for t in range(SEQ, int(lengths[i]) - PRED + 1)], dtype=np.int64)
    y = np.stack([seqs[n, t:t + PRED, 0] for n, t in ends]).astype(np.float32)
    assert not np.isnan(y).any()
    out_path = os.path.join(args.work, "predictions.npz")
    have = dict(np.load(out_path)) if os.path.exists(out_path) else {}
    have.update(ends=ends.astype(np.int32), truth=y, keys=data["keys"], lengths=lengths)

    if not args.only_timestral:
        models = {"compact": os.path.join(ci, "models", "visu_arterial_general.pth")}
        models.update({os.path.basename(p)[:-4]: p for p in sorted(glob.glob("/workspace/out/models/general_s[0-4].pth"))
                       + sorted(glob.glob("/workspace/out/models/notime_s[0-4].pth"))})
        for prefix, inputs in (("", seqs), ("alt|", data["features_50kmh"])):
            for key, file in models.items():
                f = VisuArterialForecaster(file)
                have[prefix + key] = heldout.batched(f.predict_batch, inputs, ends, SEQ, 8192)
                print(prefix + key, f.feature_names[-1], flush=True)
            for f in (Projection(), Recent(), Ridge("/workspace/out/ridge.npz")):
                have[prefix + f.name] = heldout.batched(f.predict_batch, inputs, ends, SEQ, 8192)
            n, t = ends[:, 0], ends[:, 1]
            have[prefix + "last_bin"] = np.repeat(inputs[n, t - 1, 0][:, None], PRED, 1).astype(np.float32)
        heldout.save(out_path, have)
    if not args.skip_timestral:
        for size in ("123M", "28M"):
            key = f"timestral-{size}-far"
            points, (crps, coverage), ms = heldout.run_timestral(size, ("far",), seqs, ends, y, args.device)
            have[key + "-mean"], have[key + "-median"] = points["mean"], points["median"]
            have[key + "|crps"], have[key + "|coverage80"], have[key + "|ms"] = crps, coverage, np.array(ms)
            print(f"{key}: {ms:.2f} ms per window on {args.device}", flush=True)
            heldout.save(out_path, have)
    print("PREDICT FINISHED", len(ends), "windows", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f} s")
