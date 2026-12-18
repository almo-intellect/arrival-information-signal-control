"""
Step 1 (on the rented machine): what the CityArtery trajectory files hold.

    python -I explore.py /workspace/cityartery/raw/Dataset /workspace/cityartery/work

Prints, per file: columns, rows, vehicles, vehicle types, time span, sampling interval, coordinate
ranges, lanes, video ids, speeds; writes trajectory plots (x, y coloured by lane) to work/figures.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

SSH_COLUMNS = ["track", "type", "entry_gate", "entry_time", "exit_gate", "exit_time", "dist", "avg_kmh",
               "x", "y", "kmh", "tan_acc", "lat_acc", "t", "x_px", "y_px", "t_new", "track_new", "video", "lane"]


def load_ssh(path):
    df = pd.read_csv(path, header=0, names=SSH_COLUMNS, skipinitialspace=True)
    df["type"] = df["type"].str.strip()
    return df


def main(root, work):
    os.makedirs(os.path.join(work, "figures"), exist_ok=True)
    for path in sorted(glob.glob(os.path.join(root, "Processed Data", "*.csv"))):
        name = os.path.basename(path)[:-4]
        df = load_ssh(path)
        print(f"\n=== {name}: {len(df):,} rows")
        print("raw header:", open(path).readline().strip())
        for col in ("entry_gate", "entry_time", "exit_gate", "exit_time"):
            print(f"  {col}: {df[col].astype(str).str.strip().value_counts().head(3).to_dict()}")
        print("  types:", df.groupby("type")["track"].nunique().to_dict())
        print("  tracks:", df["track"].nunique(), "track_new:", df["track_new"].nunique(),
              "(track,video) pairs:", df.groupby(["track", "video"]).ngroups)
        print("  video ids:", df["video"].value_counts().sort_index().to_dict())
        print("  t: %.3f..%.3f s; t_new: %.3f..%.3f" % (df.t.min(), df.t.max(), df.t_new.min(), df.t_new.max()))
        dt = df.sort_values(["track", "t"]).groupby("track")["t"].diff().dropna()
        print("  sampling interval (s):", dt.round(3).value_counts().head(5).to_dict())
        print("  t == t_new:", bool((df.t - df.t_new).abs().max() < 1e-6), "track == track_new:", bool((df.track == df.track_new).all()))
        print("  x_sumo %.1f..%.1f  y_sumo %.1f..%.1f  x_px %.0f..%.0f  y_px %.0f..%.0f" % (
            df.x.min(), df.x.max(), df.y.min(), df.y.max(), df.x_px.min(), df.x_px.max(), df.y_px.min(), df.y_px.max()))
        print("  speed km/h: median %.1f, p95 %.1f, max %.1f" % (df.kmh.median(), df.kmh.quantile(0.95), df.kmh.max()))
        lanes = df.groupby("lane").agg(rows=("t", "size"), tracks=("track", "nunique"), x0=("x", "min"), x1=("x", "max"),
                                        y0=("y", "min"), y1=("y", "max"), kmh=("kmh", "median"))
        print("  lanes:\n" + lanes.round(1).to_string())
        per_track = df.groupby("track").agg(t0=("t", "min"), t1=("t", "max"), n=("t", "size"), x0=("x", "first"),
                                            x1=("x", "last"), dist=("dist", "first"))
        print("  track duration s: median %.0f, max %.0f; tracks present at t=0: %d, at the end: %d" % (
            (per_track.t1 - per_track.t0).median(), (per_track.t1 - per_track.t0).max(),
            (per_track.t0 <= df.t.min() + 1.5).sum(), (per_track.t1 >= df.t.max() - 1.5).sum()))
        # coverage of time: vehicles present per minute
        present = df.groupby((df.t // 60).astype(int))["track"].nunique()
        print("  vehicles seen per minute: min %d median %d max %d over %d minutes" % (
            present.min(), present.median(), present.max(), len(present)))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(16, 8))
            sample = df[df.track % 3 == 0]
            sc = ax.scatter(sample.x, sample.y, c=sample.lane, s=0.3, cmap="tab20")
            for lane, g in df.groupby("lane"):
                ax.annotate(str(lane), (g.x.median(), g.y.median()), fontsize=9, color="k")
            ax.set_aspect("equal")
            ax.set_title(f"{name}: x_sumo, y_sumo (m), colour = lane_id")
            fig.savefig(os.path.join(work, "figures", f"{name}_xy.png"), dpi=110, bbox_inches="tight")
            plt.close(fig)
        except Exception as e:  # plots are a help, not a result
            print("  plot failed:", e)
    for path in sorted(glob.glob(os.path.join(root, "Intersection_trajectory", "*", "*", "*.csv"))):
        with open(path) as f:
            head = f.readline().strip()
            first = f.readline().strip()
        n = sum(1 for _ in open(path)) - 1
        print(f"\n=== {os.path.relpath(path, root)}: {n} vehicle rows (one row per vehicle, wide format)")
        print("  header:", head[:200])
        print("  first row:", first[:200])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
