"""
Analyses added after the protocol's results were seen (NOT pre-registered; README lists them as such).
Rented machine only.

    python -I extra.py /workspace/cityartery/work /workspace/cityartery/code [--device cpu]

1. Timestral 123M and 28M given only the last 24 bins (the multi-layout model's information), and 64 bins.
2. Seasonal naive: each future bin = the arrivals one cycle (32 bins = 160 s, the inferred cycle) earlier;
   scored on origins t >= 32 only, against every forecaster on the same origins.
3. MAE of the next 20 s by history available at the origin (bins since the start of the file).
Writes work/extra.json and adds the new forecasts to work/extra_predictions.npz.
"""

import argparse
import json
import os
import sys

import numpy as np

PRED, CYCLE = 12, 32
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import block_ids, boot, errors  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("code")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    for p in (args.code, os.path.join(args.code, "cloud_integration")):
        sys.path.insert(0, p)
    import torch
    torch.set_num_threads(16)
    import heldout
    feats = np.load(os.path.join(args.work, "features.npz"))
    seqs = feats["features"]
    d = np.load(os.path.join(args.work, "predictions.npz"))
    ends, y = d["ends"], d["truth"].astype(np.float64)
    keys = [str(k) for k in d["keys"]]
    files = np.array([keys[n].split("|")[0] for n in ends[:, 0]])
    appr = np.array([keys[n].split("|")[1] for n in ends[:, 0]])
    origins = ends[:, 1]
    extra_path = os.path.join(args.work, "extra_predictions.npz")
    have = dict(np.load(extra_path)) if os.path.exists(extra_path) else {}
    from extra_forecasters import make_timestral
    for size in ("123M", "28M"):
        for ctx in (24, 64):
            key = f"timestral-{size}-far-ctx{ctx}-mean"
            if key in have:
                continue
            f = make_timestral(size, ("far",), context=ctx, device=args.device)
            have[key] = heldout.batched(f.predict_batch, seqs, ends, ctx, 128)
            heldout.save(extra_path, have)
            print(key, "done", flush=True)
    n, t = ends[:, 0], ends[:, 1]
    seasonal = np.full(y.shape, np.nan)
    ok = t >= CYCLE
    for j in range(PRED):
        seasonal[ok, j] = seqs[n[ok], t[ok] + j - CYCLE, 0]
    have["seasonal_naive_32"] = seasonal.astype(np.float32)
    heldout.save(extra_path, have)

    preds = {k: d[k].astype(np.float64) for k in ("compact", "projection", "recent", "last_bin", "ridge",
                                                  "timestral-123M-far-mean", "timestral-28M-far-mean")}
    preds.update({k: v.astype(np.float64) for k, v in have.items()})
    res = {"note": "not pre-registered; added after the protocol's results were seen", "groups": {}}
    for gname, sel_g in {"primary_EW": np.isin(appr, ("E", "W")), "E": appr == "E", "W": appr == "W"}.items():
        out = {}
        for subset, sel in (("all_origins", sel_g), ("origins_t_ge_32", sel_g & ok)):
            b = block_ids(files[sel], origins[sel], 160)
            base = errors(preds["projection"][sel], y[sel])
            out[subset] = {"windows": int(sel.sum())}
            for k, p in preds.items():
                if np.isnan(p[sel]).any():
                    continue
                e = errors(p[sel], y[sel])
                m, lo, hi, nb = boot(e, b)
                dm, dlo, dhi, _ = boot(e - base, b)
                out[subset][k] = {"next_20s_mae": m, "interval_95": [lo, hi], "minus_projection": dm,
                                  "minus_projection_interval_95": [dlo, dhi]}
        bands = [(24, 32), (32, 64), (64, 96), (96, 128), (128, 163)]
        out["by_history_bins"] = {}
        for lo_, hi_ in bands:
            sel = sel_g & (t >= lo_) & (t < hi_)
            out["by_history_bins"][f"{lo_}-{hi_ - 1}"] = {"windows": int(sel.sum()), **{
                k: float(errors(preds[k][sel], y[sel]).mean()) for k in
                ("compact", "projection", "last_bin", "timestral-123M-far-mean", "timestral-123M-far-ctx24-mean",
                 "timestral-123M-far-ctx64-mean")}}
        res["groups"][gname] = out
        print(f"== {gname}")
        for subset in ("all_origins", "origins_t_ge_32"):
            print(f"  {subset} ({out[subset]['windows']} windows)")
            for k, v in out[subset].items():
                if k != "windows":
                    print(f"    {k:34s} {v['next_20s_mae']:.3f} [{v['interval_95'][0]:.3f}, {v['interval_95'][1]:.3f}] minus proj "
                          f"{v['minus_projection']:+.3f} [{v['minus_projection_interval_95'][0]:+.3f}, {v['minus_projection_interval_95'][1]:+.3f}]")
        for band, v in out["by_history_bins"].items():
            print(f"  history {band} bins: " + ", ".join(f"{k} {x:.2f}" if k != "windows" else f"{x} windows" for k, x in v.items()))
    json.dump(res, open(os.path.join(args.work, "extra.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
