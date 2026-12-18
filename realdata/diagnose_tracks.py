"""
Track quality on each approach (rented machine): continuity across the ~290.7 s video boundaries, tracks
that start inside the view (driveways, occlusion or broken tracks), and tracks that end before the stop line.

    python -I diagnose_tracks.py /workspace/cityartery/raw/Dataset /workspace/cityartery/work
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry import APPROACHES, position, ssh_files, vehicles  # noqa: E402
from load import load_ssh  # noqa: E402


def main(root, work):
    geo = json.load(open(os.path.join(work, "geometry.json")))
    for p in ssh_files(root):
        full = load_ssh(p)
        df = vehicles(full)
        name = os.path.basename(p)[9:-4]
        bounds = sorted(full.groupby("video").t_new.min().tolist())[1:]
        jumps = []
        for _, g in df.groupby("track_new"):
            v = g.video.to_numpy()
            for k in np.where(np.diff(v) != 0)[0]:
                dt = g.t_new.iloc[k + 1] - g.t_new.iloc[k]
                dd = np.hypot(g.x.iloc[k + 1] - g.x.iloc[k], g.y.iloc[k + 1] - g.y.iloc[k])
                jumps.append((dt, dd, g.kmh.iloc[k] / 3.6))
        j = np.asarray(jumps)
        print(f"== {name}: video boundaries at {np.round(bounds, 2)}; vehicle tracks spanning a boundary {len(j)}; "
              f"time step there p50 {np.median(j[:, 0]):.3f} s; position jump p50 {np.median(j[:, 1]):.2f} m, "
              f"p90 {np.percentile(j[:, 1], 90):.2f} m; |jump - speed*dt| p90 {np.percentile(np.abs(j[:, 1] - j[:, 2] * j[:, 0]), 90):.2f} m")
        for a, spec in APPROACHES.items():
            on = df[df.lane.isin(spec["through"] + spec["slip"])].copy()
            on["d"], _ = position(geo, a, on.x, on.y)
            view = on.d.max()
            s = on.groupby("track_new").agg(d0=("d", "first"), t0=("t_new", "first"), d1=("d", "last"),
                                             t1=("t_new", "last"), v0=("kmh", "first"))
            mid = s[(s.d0 < view - 15) & (s.t0 > 5)]
            tb = np.asarray(bounds)
            near = (np.min(np.abs(mid.t0.to_numpy()[:, None] - tb[None, :]), axis=1) < 3) if len(mid) else np.zeros(0, bool)
            ends = s[(s.d1 > 3) & (s.t1 < s.t1.max() - 2)]
            paired = 0
            for tid, r in mid.iterrows():
                c = ends[(ends.t1 <= r.t0) & (ends.t1 >= r.t0 - 4) & (np.abs(ends.d1 - r.d0) < 12) & (ends.index != tid)]
                paired += len(c) > 0
            pct = np.percentile(mid.d0, [10, 50, 90]).round(0) if len(mid) else []
            v0 = np.median(mid.v0) / 3.6 if len(mid) else float("nan")
            print(f"   {a}: view {view:.0f} m; mid-view starts {len(mid)} (within 3 s of a video boundary: {int(near.sum())}; "
                  f"a track ended within 12 m in the 4 s before: {paired}); their speed p50 {v0:.1f} m/s, position p10/50/90 {pct}; "
                  f"tracks ending >5 m before the stop line (not at file end): {int(((s.d1 > 5) & (s.t1 < s.t1.max() - 2)).sum())}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
