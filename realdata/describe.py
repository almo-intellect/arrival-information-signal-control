"""
Descriptive numbers needed to place the detectors (rented machine; no forecasts are computed here).

    python -I describe.py /workspace/cityartery/raw/Dataset /workspace/cityartery/work
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry import ssh_files  # noqa: E402
from trajectories import approach_paths  # noqa: E402


def main(root, work):
    geo = json.load(open(os.path.join(work, "geometry.json")))
    speeds = {a: [] for a in "EWSN"}
    for f in ssh_files(root):
        name = os.path.basename(f)[9:-4]
        paths = approach_paths(f, geo)
        for a, p in paths.items():
            view = np.percentile(p.d, 99.9)
            s = p.groupby("track").agg(d0=("d", "first"), t0=("t", "first"), d1=("d", "last"), slip=("slip", "first"),
                                        vmax=("v", "max"))
            late = s[s.t0 > 5]
            inset = view - late.d0
            slip_end = s[s.slip].d1
            print(f"{name} {a}: view {view:.0f} m; vehicles entering after t=5 s: {len(late)}; first sample this far inside the "
                  f"view edge p50/p75/p90/p95 {np.percentile(inset, [50, 75, 90, 95]).round(1)} m; "
                  f"slip vehicles {len(slip_end)}, last on-approach position p10/50/90 "
                  f"{np.percentile(slip_end, [10, 50, 90]).round(0) if len(slip_end) else '-'}")
            speeds[a].append(p[(p.d > 0) & (p.d < view - 5)].v.to_numpy())
    for a, v in speeds.items():
        v = np.concatenate(v)
        print(f"{a}: sample speeds on the approach (m/s) p50 {np.median(v):.1f} p85 {np.percentile(v, 85):.1f} "
              f"p95 {np.percentile(v, 95):.1f}; moving (>1.39 m/s) p50 {np.median(v[v > 1.39]):.1f} p85 {np.percentile(v[v > 1.39], 85):.1f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
