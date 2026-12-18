"""
Per-approach vehicle paths from the ssh_data_* files (rented machine only).

A vehicle (Track ID-new) belongs to the approach on whose inbound lanes (through or slip, geometry.APPROACHES)
it has most samples. Its samples up to and including its last sample on those lanes are 'on the approach'
whatever their lane label (many samples carry lane_id -1, not map-matched), provided they lie within
MAX_LATERAL m of the approach's centreline; d = metres upstream of the stop line along the centreline.
Departure from the approach: the last on-approach sample (stop line crossed or slip lane left).
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry import APPROACHES, position, vehicles  # noqa: E402
from load import load_ssh  # noqa: E402

MAX_LATERAL = 10.0  # m from the inbound centreline (the inbound carriageway is 4-5 lanes wide)
MIN_LANE_SAMPLES = 2


def approach_paths(path: str, geo: dict) -> dict:
    """-> {approach: DataFrame(track, t, d, v, lat, slip, type)} sorted by track and time"""
    df = vehicles(load_ssh(path))
    lanes = {a: set(s["through"] + s["slip"]) for a, s in APPROACHES.items()}
    counts = pd.DataFrame({a: df.lane.isin(l).groupby(df.track_new).sum() for a, l in lanes.items()})
    owner = counts.idxmax(axis=1).where(counts.max(axis=1) >= MIN_LANE_SAMPLES)
    out = {}
    for a, spec in APPROACHES.items():
        ids = owner.index[owner == a]
        g = df[df.track_new.isin(ids)].copy()
        on_lane = g.lane.isin(lanes[a])
        # index of each track's last sample on the approach's lanes
        g["k"] = g.groupby("track_new").cumcount()
        g["last"] = g.track_new.map(g[on_lane].groupby("track_new")["k"].max())
        g["slip"] = g.track_new.map(g[g.lane.isin(spec["slip"])].groupby("track_new").size()).fillna(0) > 0
        # non-slip vehicles keep the first sample after their last approach-lane sample (inside the junction,
        # usually lane -1), so that the stop-line crossing between the two can be interpolated
        g = g[(g["k"] <= g["last"]) | ((g["k"] == g["last"] + 1) & ~g["slip"])].copy()
        g["d"], g["lat"] = position(geo, a, g.x.to_numpy(), g.y.to_numpy())
        g = g[(g["lat"] <= MAX_LATERAL) | (g["k"] == g["last"] + 1)]
        out[a] = pd.DataFrame({"track": g.track_new.to_numpy(), "t": g.t_new.to_numpy(), "d": g["d"].to_numpy(),
                               "v": g.kmh.to_numpy() / 3.6, "lat": g["lat"].to_numpy(), "slip": g["slip"].to_numpy(),
                               "type": g["type"].to_numpy()}).sort_values(["track", "t"]).reset_index(drop=True)
    return out


def crossings(p: pd.DataFrame, at: float) -> pd.DataFrame:
    """Times at which vehicles pass `at` m upstream of the stop line going downstream (linear interpolation
    between consecutive samples); one per vehicle at most (the first)"""
    d, t, tr = p.d.to_numpy(), p.t.to_numpy(), p.track.to_numpy()
    same = tr[1:] == tr[:-1]
    cross = same & (d[:-1] > at) & (d[1:] <= at)
    i = np.where(cross)[0]
    frac = (d[i] - at) / np.maximum(d[i] - d[i + 1], 1e-9)
    out = pd.DataFrame({"track": tr[i], "t": t[i] + frac * (t[i + 1] - t[i]), "slip": p.slip.to_numpy()[i]})
    return out.drop_duplicates("track", keep="first").reset_index(drop=True)


def states_at(p: pd.DataFrame, times: np.ndarray) -> list:
    """For each time: arrays (d, v) of the vehicles on the approach then (linear interpolation within a track's
    samples; a vehicle exists from its first to its last on-approach sample)"""
    res = [([], []) for _ in times]
    for _, g in p.groupby("track", sort=False):
        t, d, v = g.t.to_numpy(), g.d.to_numpy(), g.v.to_numpy()
        lo, hi = np.searchsorted(times, t[0]), np.searchsorted(times, t[-1], side="right")
        for k in range(lo, hi):
            res[k][0].append(np.interp(times[k], t, d))
            res[k][1].append(np.interp(times[k], t, v))
    return [(np.asarray(a), np.asarray(b)) for a, b in res]


if __name__ == "__main__":
    root, work = sys.argv[1], sys.argv[2]
    from geometry import ssh_files
    geo = json.load(open(os.path.join(work, "geometry.json")))
    for f in ssh_files(root):
        paths = approach_paths(f, geo)
        print("==", os.path.basename(f))
        for a, p in paths.items():
            s = p.groupby("track").agg(d0=("d", "first"), t0=("t", "first"), d1=("d", "last"), t1=("t", "last"))
            view = np.percentile(p.d, 99.9)
            mid = s[(s.d0 < view - 15) & (s.t0 > 5)]
            tend = p.t.max()
            print(f"  {a}: {len(s)} vehicles, view p99.9 {view:.0f} m; started >15 m inside the view after t=5 s: {len(mid)} "
                  f"(position p10/50/90 {np.percentile(mid.d0, [10, 50, 90]).round(0) if len(mid) else '-'}); "
                  f"ended >5 m before the stop line before the file end: {int(((s.d1 > 5) & (s.t1 < tend - 2)).sum())} "
                  f"(position p10/50/90 {np.percentile(s[(s.d1 > 5) & (s.t1 < tend - 2)].d1, [10, 50, 90]).round(0) if ((s.d1 > 5) & (s.t1 < tend - 2)).any() else '-'})")
