"""
Scores and intervals of PROTOCOL.md from work/predictions.npz (rented machine).

    python -I analyze.py /workspace/cityartery/work /workspace/cityartery/work/cityartery.json

Primary: mean absolute error of the vehicles arriving in the next 20 s, multi-layout model minus projection,
pooled over the E and W windows; 95% percentile interval from 10,000 resamples (seed 0) of 160 s blocks of
origins within a file (E and W share blocks).
"""

import json
import sys

import numpy as np

BIN = 5.0
REPS, SEED = 10_000, 0
PRIMARY = ("E", "W")
BASE = "projection"
ORDER = ["compact", "projection", "recent", "ridge", "last_bin"] + [f"general_s{i}" for i in range(5)] + \
        ["general_mean"] + [f"notime_s{i}" for i in range(5)] + ["notime_mean", "timestral-123M-far-mean",
                                                                 "timestral-28M-far-mean", "timestral-123M-far-median",
                                                                 "timestral-28M-far-median"]


def errors(pred, y, k=4):
    return np.abs(pred[:, :k].sum(1) - y[:, :k].sum(1))


def block_ids(files, origins, seconds):
    lab = np.array([f"{f}|{int(BIN * t // seconds)}" for f, t in zip(files, origins)])
    _, ids = np.unique(lab, return_inverse=True)
    return ids


def boot(values, blocks, reps=REPS, seed=SEED):
    """Mean over windows; 95% percentile interval from resampling blocks with replacement"""
    nb = blocks.max() + 1
    sums = np.bincount(blocks, weights=values, minlength=nb)
    cnts = np.bincount(blocks, minlength=nb).astype(float)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, nb, size=(reps, nb))
    means = sums[draw].sum(1) / cnts[draw].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi), int(nb)


def main(work, out):
    d = np.load(f"{work}/predictions.npz")
    keys = [str(k) for k in d["keys"]]
    ends, y = d["ends"], d["truth"].astype(np.float64)
    files = np.array([keys[n].split("|")[0] for n in ends[:, 0]])
    appr = np.array([keys[n].split("|")[1] for n in ends[:, 0]])
    origins = ends[:, 1]
    preds = {k: d[k].astype(np.float64) for k in d.files if d[k].ndim == 2 and d[k].shape == y.shape and k != "truth"}
    for prefix in ("", "alt|"):
        for fam in ("general", "notime"):
            members = [preds[f"{prefix}{fam}_s{i}"] for i in range(5) if f"{prefix}{fam}_s{i}" in preds]
            if members:  # mean of the five models' errors is computed below; keep a marker forecast
                preds[f"{prefix}{fam}_members"] = np.stack(members)

    def err(name, sel, k=4, prefix=""):
        if name.endswith("_mean") and name.split("_")[0] in ("general", "notime"):
            m = preds[f"{prefix}{name.split('_')[0]}_members"][:, sel]
            return np.mean([errors(p, y[sel], k) for p in m], axis=0)
        return errors(preds[prefix + name][sel], y[sel], k)

    names = [n for n in ORDER if n in preds or n.endswith("_mean")]
    res = {"protocol": "PROTOCOL.md", "measure": "MAE of vehicles arriving in the next 20 s (bins 1-4)",
           "resampling": f"{REPS} bootstrap resamples (seed {SEED}) of 160 s origin blocks within a file; 95% percentile",
           "groups": {}}
    groups = {"primary_EW": np.isin(appr, PRIMARY), "E": appr == "E", "W": appr == "W", "S_exploratory": appr == "S"}
    for gname, sel in groups.items():
        b160 = block_ids(files[sel], origins[sel], 160)
        b320 = block_ids(files[sel], origins[sel], 320)
        stride = ((origins[sel] - 24) % 12) == 0
        ys = y[sel]
        g = {"windows": int(sel.sum()), "blocks_160s": int(b160.max() + 1), "blocks_320s": int(b320.max() + 1),
             "windows_one_per_minute": int(stride.sum()),
             "truth_next_20s_mean": float(ys[:, :4].sum(1).mean()), "truth_next_20s_sd": float(ys[:, :4].sum(1).std()),
             "truth_per_bin_mean": float(ys.mean()), "forecasters": {}}
        base = err(BASE, sel)
        for n in names:
            e = err(n, sel)
            m, lo, hi, _ = boot(e, b160)
            dm, dlo, dhi, _ = boot(e - base, b160)
            _, dlo2, dhi2, _ = boot(e - base, b320)
            ent = {"next_20s_mae": m, "interval_95": [lo, hi], "minus_projection": dm, "minus_projection_interval_95": [dlo, dhi],
                   "minus_projection_interval_95_blocks_320s": [dlo2, dhi2],
                   "next_10s_mae": float(err(n, sel, 2).mean()), "next_30s_mae": float(err(n, sel, 6).mean()),
                   "next_20s_mae_one_origin_per_minute": float(e[stride].mean()),
                   "minus_projection_one_origin_per_minute": float((e - base)[stride].mean()),
                   "share_windows_better_than_projection": float((e < base).mean()),
                   "share_windows_worse_than_projection": float((e > base).mean())}
            if not n.endswith("_mean"):
                p = preds[n][sel]
                ent["per_bin_mae"] = [float(v) for v in np.abs(p - ys).mean(0)]
                ent["mean_forecast_next_20s"] = float(p[:, :4].sum(1).mean())
            per_file = {}
            for f in np.unique(files[sel]):
                s2 = files[sel] == f
                per_file[f] = {"windows": int(s2.sum()), "mae": float(e[s2].mean()), "minus_projection": float((e - base)[s2].mean())}
            ent["per_file"] = per_file
            if f"{n}|crps" in d.files:
                ent["crps_per_bin"] = float(d[f"{n}|crps"][sel].mean())
                ent["coverage80"] = float(d[f"{n}|coverage80"][sel].mean())
            g["forecasters"][n] = ent
        # travel-time sensitivity (50 km/h): forecasters that read travel_time
        alt_base = err(BASE, sel, prefix="alt|")
        g["sensitivity_50kmh"] = {}
        for n in ["compact", "projection", "recent", "ridge", "general_mean", "notime_mean"]:
            if (n.endswith("_mean") and f"alt|{n.split('_')[0]}_members" in preds) or f"alt|{n}" in preds:
                e = err(n, sel, prefix="alt|")
                g["sensitivity_50kmh"][n] = {"next_20s_mae": float(e.mean()), "minus_projection_50kmh": float((e - alt_base).mean())}
        res["groups"][gname] = g
        print(f"\n== {gname}: {g['windows']} windows, {g['blocks_160s']} blocks of 160 s; truth next 20 s mean {g['truth_next_20s_mean']:.2f} sd {g['truth_next_20s_sd']:.2f}")
        for n, ent in g["forecasters"].items():
            print(f"  {n:26s} MAE20 {ent['next_20s_mae']:6.3f} [{ent['interval_95'][0]:.3f}, {ent['interval_95'][1]:.3f}]  "
                  f"minus proj {ent['minus_projection']:+.3f} [{ent['minus_projection_interval_95'][0]:+.3f}, {ent['minus_projection_interval_95'][1]:+.3f}]"
                  f" (320 s [{ent['minus_projection_interval_95_blocks_320s'][0]:+.3f}, {ent['minus_projection_interval_95_blocks_320s'][1]:+.3f}])"
                  f"  1/min {ent['next_20s_mae_one_origin_per_minute']:.3f}  10s {ent['next_10s_mae']:.3f} 30s {ent['next_30s_mae']:.3f}")
        print("  50 km/h:", {k: round(v["minus_projection_50kmh"], 3) for k, v in g["sensitivity_50kmh"].items()})
    import os
    meta_path = os.path.join(work, "features_meta.json")
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        res["design"], res["approaches"], res["checks"] = meta["design"], meta["approaches"], meta["checks"]
    man = os.path.join(os.path.dirname(work), "raw", "manifest.json")
    if os.path.exists(man):
        m = json.load(open(man))
        res["data_files"] = [{k: f[k] for k in ("folder", "file", "size", "sha256", "ok", "duplicate_of")} for f in m]
    for key in ("timestral-123M-far|ms", "timestral-28M-far|ms"):
        if key in d.files:
            res.setdefault("timestral_ms_per_window", {})[key.split("|")[0]] = float(d[key])
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
