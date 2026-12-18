"""
Geometry of the junction in the ssh_data_* files (SUMO coordinates, m), used on the rented machine.

Approach membership comes from the files' lane_id (map-matched SUMO lanes); the position of a sample
along its approach is the arc length along a centreline fitted to the approach's inbound samples,
measured upstream from the stop line (s = 0 at the stop line, s > 0 upstream).

    python -I geometry.py /workspace/cityartery/raw/Dataset /workspace/cityartery/work

prints, per approach: centreline, stop line, where tracks start (view edge, driveways), speeds; writes
time-space diagrams to work/figures/ts_<file>_<approach>.png and the centrelines to work/geometry.json.
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import VEHICLES, load_ssh  # noqa: E402

# Inbound lanes per approach (by the side of the road and direction of travel, right-hand traffic):
# 'through' lanes reach the stop line; 'slip' is the separate right-turn lane that bypasses the signal.
# 'axis' is the coordinate that grows away from the junction along the approach (+x east, -x west, ...).
APPROACHES = {
    "E": {"through": [0, 1, 2, 3, 4, 5, 6, 7], "slip": [8], "axis": ("x", +1)},   # westbound, from the east
    "W": {"through": [14, 15, 16, 17], "slip": [18], "axis": ("x", -1)},          # eastbound, from the west
    "S": {"through": [9, 10, 11, 12], "slip": [13], "axis": ("y", -1)},           # northbound, from the south
    "N": {"through": [19, 20, 21, 22], "slip": [23], "axis": ("y", +1)},          # southbound, from the north
}
OUTBOUND = {"E": [24, 25, 26, 27], "W": [32, 33, 34, 35], "S": [28, 29, 30, 31], "N": [36, 37, 38, 39]}
HALT = 1.39  # m/s, SUMO's halting threshold (the simulator's zone_queue)
STEP = 2.0  # m, centreline resolution


def ssh_files(root):
    return sorted(glob.glob(os.path.join(root, "Processed Data", "ssh_data_*.csv")))


def vehicles(df):
    return df[df["type"].isin(VEHICLES + ("Tuk-Tuk",))]


def centreline(points: pd.DataFrame, axis: str, sign: int):
    """Median cross-coordinate per STEP of the axis coordinate (through lanes) -> polyline ordered away from the junction"""
    other = "y" if axis == "x" else "x"
    u = points[axis].to_numpy() * sign
    lo, hi = np.percentile(u, 0.5), np.percentile(u, 99.5)
    edges = np.arange(lo, hi + STEP, STEP)
    k = np.digitize(u, edges)
    rows = []
    for i in range(1, len(edges)):
        sel = k == i
        if sel.sum() >= 20:
            rows.append((edges[i - 1] + STEP / 2, float(np.median(points[other].to_numpy()[sel]))))
    rows = np.asarray(rows)
    # smooth the cross-coordinate (running median over 5 steps)
    v = pd.Series(rows[:, 1]).rolling(5, center=True, min_periods=1).median().to_numpy()
    a = rows[:, 0] * sign
    xy = np.stack([a, v], 1) if axis == "x" else np.stack([v, a], 1)
    return xy


def arc(xy):
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])


def project(xy, s_line, px, py, extend=True):
    """Arc length (along the polyline) of the nearest point of the polyline to each (px, py), and the lateral offset;
    extend: the first segment continues past the polyline's junction end"""
    a, b = xy[:-1], xy[1:]
    d = b - a
    L2 = (d ** 2).sum(1)
    P = np.stack([px, py], 1)
    best_s = np.full(len(P), np.nan)
    best_d = np.full(len(P), np.inf)
    for i in range(len(a)):
        # the first segment (at the junction) extends into the junction, so that positions past the stop
        # line come out negative
        t = np.clip(((P - a[i]) @ d[i]) / L2[i], -np.inf if (i == 0 and extend) else 0.0, 1.0)
        q = a[i] + t[:, None] * d[i]
        dist = np.hypot(*(P - q).T)
        better = dist < best_d
        best_d[better] = dist[better]
        best_s[better] = s_line[i] + t[better] * np.sqrt(L2[i])
    return best_s, best_d


def build(root):
    """Centreline per approach from the through lanes of all files pooled, and the stop line"""
    frames = [vehicles(load_ssh(p)) for p in ssh_files(root)]
    allv = pd.concat(frames)
    geo = {}
    for a, spec in APPROACHES.items():
        axis, sign = spec["axis"]
        pts = allv[allv.lane.isin(spec["through"])]
        xy = centreline(pts, axis, sign)
        s_line = arc(xy)
        s, lat = project(xy, s_line, pts.x.to_numpy(), pts.y.to_numpy(), extend=False)
        stopped = s[(pts.kmh.to_numpy() / 3.6 < HALT)]
        # stop line: the downstream edge of where vehicles stand (0.5th percentile of stopped positions)
        stop = float(np.percentile(stopped, 0.5))
        geo[a] = {"xy": xy.round(2).tolist(), "s": s_line.round(2).tolist(), "stop_s": round(stop, 2),
                  "lateral_p95": float(np.percentile(lat, 95))}
    return geo


def position(geo, a, x, y):
    """Distance upstream of approach a's stop line (m) and lateral offset from its centreline"""
    g = geo[a]
    s, lat = project(np.asarray(g["xy"]), np.asarray(g["s"]), np.asarray(x, float), np.asarray(y, float))
    return s - g["stop_s"], lat


def main(root, work):
    os.makedirs(os.path.join(work, "figures"), exist_ok=True)
    geo = build(root)
    json.dump(geo, open(os.path.join(work, "geometry.json"), "w"))
    for a, g in geo.items():
        xy = np.asarray(g["xy"])
        print(f"{a}: centreline {len(xy)} points, length {g['s'][-1]:.1f} m, stop line at s={g['stop_s']:.1f} "
              f"(x={np.interp(g['stop_s'], g['s'], xy[:, 0]):.1f}, y={np.interp(g['stop_s'], g['s'], xy[:, 1]):.1f}), "
              f"lateral p95 {g['lateral_p95']:.1f} m")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for p in ssh_files(root):
        name = os.path.basename(p)[4:-4]
        df = vehicles(load_ssh(p))
        print(f"\n== {name}: {df.track_new.nunique()} motor vehicles (Car, Bus, Medium, Heavy, Tuk-Tuk); "
              f"motorcycles {load_ssh(p).query('type == \"Motorcycle\"').track_new.nunique()}")
        for a, spec in APPROACHES.items():
            on = df[df.lane.isin(spec["through"] + spec["slip"])].copy()
            on["d"], on["lat"] = position(geo, a, on.x, on.y)
            first = on.groupby("track_new").agg(d0=("d", "first"), t0=("t_new", "first"), d1=("d", "last"),
                                                 lane0=("lane", "first"), lat0=("lat", "first"))
            view = on.d.max()
            print(f"  {a}: {len(first)} vehicles on the approach; view reaches {view:.0f} m upstream; "
                  f"first position p10/p50/p90 {np.percentile(first.d0, [10, 50, 90]).round(0)}; "
                  f"started >15 m inside the view: {(first.d0 < view - 15).sum()} "
                  f"(of which at t>5 s: {((first.d0 < view - 15) & (first.t0 > 5)).sum()})")
            movers = on[(on.d > 20) & (on.d < view - 5)]
            print(f"     speed m/s of samples 20 m..edge: p50 {np.median(movers.kmh) / 3.6:.1f} "
                  f"p85 {np.percentile(movers.kmh, 85) / 3.6:.1f}; "
                  f"through lanes: {sorted(on[on.lane.isin(spec['through'])].lane.unique().tolist())}")
            fig, ax = plt.subplots(figsize=(18, 5))
            for tid, g in on.groupby("track_new"):
                ax.plot(g.t_new, g.d, lw=0.6, color="C1" if g.lane.isin(spec["slip"]).any() else "C0")
            ax.axhline(0, color="k", lw=0.5)
            ax.axhline(80, color="r", lw=0.5)
            ax.set_ylim(-20, view + 5)
            ax.set_xlabel("t_new (s)")
            ax.set_ylabel("m upstream of stop line")
            ax.set_title(f"{name} approach {a} (orange: slip lane)")
            fig.savefig(os.path.join(work, "figures", f"ts_{name}_{a}.png"), dpi=70, bbox_inches="tight")
            plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
