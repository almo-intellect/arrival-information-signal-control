"""
Detector features from the CityArtery ssh_data_* trajectories, in the order of network_sim.APPROACH_FEATURES,
and the checks of PROTOCOL.md (rented machine only).

    python -I features.py /workspace/cityartery/raw/Dataset /workspace/cityartery/work

Writes work/features.npz (one sequence [bins, 9] per file and approach, NaN-padded to the longest file) and
work/features_meta.json (detector positions, travel times, green intervals, checks).
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry import ssh_files  # noqa: E402
from load import load_ssh  # noqa: E402
from trajectories import approach_paths, crossings, states_at  # noqa: E402

BIN = 5.0
HALT = 1.39
FEATURES = ("arrivals", "far", "zone_cars", "zone_queue", "green", "upstream_queue", "upstream_green", "travel_time",
            "upstream_side_queue")  # network_sim.APPROACH_FEATURES (checked against the code in score.py)
# PROTOCOL.md: positions in m upstream of the stop line, and the files used per approach
DESIGN = {
    "E": {"group": "primary", "advance": 80.0, "far": 135.0, "lanes": 4,
          "files": ["20240604_2", "20240605_1", "20240605_2", "20240605_3"]},
    "W": {"group": "primary", "advance": 80.0, "far": 100.0, "lanes": 4,
          "files": ["20240604_1", "20240604_2", "20240605_1", "20240605_2", "20240605_3"]},
    "S": {"group": "exploratory", "advance": 30.0, "far": 60.0, "lanes": 4,
          "files": ["20240604_1", "20240604_2", "20240605_1", "20240605_2", "20240605_3"]},
}
GAP, MIN_CLUSTER, LEAD, TAIL = 12.0, 3, 2.0, 1.0  # green inference (PROTOCOL.md)
ALT_SPEED = 50 / 3.6  # sensitivity: travel time at 50 km/h


def greens(stopline_times: np.ndarray):
    """Green intervals from stop-line crossing times: clusters split at gaps > GAP s, >= MIN_CLUSTER crossings,
    [first - LEAD, last - TAIL]; also the clusters' crossing times"""
    t = np.sort(np.asarray(stopline_times, float))
    if len(t) == 0:
        return [], []
    cuts = np.where(np.diff(t) > GAP)[0] + 1
    out, members = [], []
    for c in np.split(t, cuts):
        if len(c) >= MIN_CLUSTER:
            out.append((float(c[0] - LEAD), float(max(c[-1] - TAIL, c[0] - LEAD + 1.0))))
            members.append(c)
    return out, members


def green_share(intervals, n_bins):
    share = np.zeros(n_bins)
    for g0, g1 in intervals:
        for k in range(max(0, int(g0 // BIN)), min(n_bins, int(g1 // BIN) + 1)):
            lo, hi = k * BIN, (k + 1) * BIN
            share[k] += max(0.0, min(hi, g1) - max(lo, g0)) / BIN
    return np.clip(share, 0.0, 1.0)


def counts(times, n_bins):
    k = np.floor(np.asarray(times, float) / BIN).astype(int)
    k = k[(k >= 0) & (k < n_bins)]
    return np.bincount(k, minlength=n_bins).astype(float)


def main(root, work):
    geo = json.load(open(os.path.join(work, "geometry.json")))
    files = {os.path.basename(f)[9:-4]: f for f in ssh_files(root)}
    paths, ends = {}, {}
    for name, f in files.items():
        paths[name] = approach_paths(f, geo)
        ends[name] = float(load_ssh(f).t_new.max())
    meta = {"design": DESIGN, "bin_s": BIN, "approaches": {}, "checks": {}}
    # travel time: v_ff = 85th percentile of moving samples between the two points, pooled over the approach's files
    for a, spec in DESIGN.items():
        v = np.concatenate([p[(p.d > spec["advance"]) & (p.d <= spec["far"]) & (p.v > HALT)].v.to_numpy()
                            for name in spec["files"] for p in [paths[name][a]]])
        v_ff = float(np.percentile(v, 85))
        dist = spec["far"] - spec["advance"]
        meta["approaches"][a] = {"v_ff_mps": round(v_ff, 3), "moving_samples": int(len(v)),
                                 "speed_p95_mps": round(float(np.percentile(v, 95)), 3),
                                 "travel_time_s": round(dist / v_ff, 3), "travel_time_50kmh_s": round(dist / ALT_SPEED, 3),
                                 "lag_bins": int(max(1, np.ceil(dist / v_ff / BIN))),
                                 "lag_bins_50kmh": int(max(1, np.ceil(dist / ALT_SPEED / BIN)))}
    seqs, keys, alt = [], [], []
    for a, spec in DESIGN.items():
        tt = meta["approaches"][a]["travel_time_s"]
        for name in spec["files"]:
            p = paths[name][a]
            n_bins = int(np.floor(ends[name] / BIN))
            arr_c = crossings(p, spec["advance"])
            far_c = crossings(p, spec["far"])
            stop_c = crossings(p[~p.slip], 0.0)
            arrivals, far = counts(arr_c.t, n_bins), counts(far_c.t, n_bins)
            times = BIN * (np.arange(n_bins) + 1)
            st = states_at(p, times)
            zone_cars = np.array([((d >= 0) & (d < spec["advance"])).sum() for d, v in st], float)
            zone_queue = np.array([((d >= 0) & (d < spec["advance"]) & (v < HALT)).sum() for d, v in st], float)
            intervals, members = greens(stop_c.t.to_numpy())
            green = green_share(intervals, n_bins)
            x = np.zeros((n_bins, len(FEATURES)))
            x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4] = arrivals, far, zone_cars, zone_queue, green
            x[:, 5], x[:, 6], x[:, 7], x[:, 8] = 0.0, 1.0, tt, 0.0
            seqs.append(x)
            keys.append(f"{name}|{a}")
            y = x.copy()
            y[:, 7] = meta["approaches"][a]["travel_time_50kmh_s"]
            alt.append(y)
            # --- checks ---
            between0 = ((st[0][0] > spec["advance"]) & (st[0][0] <= spec["far"])).sum()
            between1 = ((st[-1][0] > spec["advance"]) & (st[-1][0] <= spec["far"])).sum()
            n_far = int(((far_c.t >= BIN) & (far_c.t < times[-1])).sum())
            n_adv = int(((arr_c.t >= BIN) & (arr_c.t < times[-1])).sum())
            s = p.groupby("track").agg(d0=("d", "first"), t0=("t", "first"), d1=("d", "last"), t1=("t", "last"))
            appeared = int(((s.d0 > spec["advance"]) & (s.d0 <= spec["far"]) & (s.t0 > BIN) & (s.t0 < times[-1])).sum())
            vanished = int(((s.d1 > spec["advance"]) & (s.d1 <= spec["far"]) & (s.t1 > BIN) & (s.t1 < times[-1])).sum())
            # saturation flow: rate after the 4th crossing of discharges with >= 8 crossings
            rates = [(len(c) - 4) / (c[-1] - c[3]) for c in members if len(c) >= 8 and c[-1] > c[3]]
            g_len = [g1 - g0 for g0, g1 in intervals]
            starts = [g0 for g0, _ in intervals]
            meta["checks"][f"{name}|{a}"] = {
                "bins": n_bins, "vehicles": int(s.shape[0]),
                "far_count": n_far, "advance_count": n_adv,
                "stock_between_start": int(between0), "stock_between_end": int(between1),
                "unexplained_far_minus_advance_minus_stock_change": int(n_far - n_adv - (between1 - between0)),
                "first_seen_between_loops": appeared, "last_seen_between_loops": vanished,
                "stopline_crossings_nonslip": int(len(stop_c)), "slip_vehicles": int(s.index.isin(p[p.slip].track).sum()),
                "greens": [[round(g0, 1), round(g1, 1)] for g0, g1 in intervals],
                "green_s_median": float(np.median(g_len)) if g_len else None,
                "cycle_s": [round(b - a_, 1) for a_, b in zip(starts[:-1], starts[1:])],
                "saturation_veh_per_h_per_lane_median": round(float(np.median(rates)) * 3600 / spec["lanes"], 0) if rates else None,
                "saturation_discharges": len(rates),
                "mean_arrivals_per_bin": round(float(arrivals.mean()), 3), "mean_far_per_bin": round(float(far.mean()), 3),
                "mean_zone_cars": round(float(zone_cars.mean()), 2), "mean_zone_queue": round(float(zone_queue.mean()), 2),
                "mean_green": round(float(green.mean()), 3),
            }
            c = meta["checks"][f"{name}|{a}"]
            print(f"{name} {a}: bins {n_bins}; far {n_far} advance {n_adv} stock {between0}->{between1} unexplained "
                  f"{c['unexplained_far_minus_advance_minus_stock_change']} (first seen between {appeared}, last seen between "
                  f"{vanished}); greens {len(intervals)} median {c['green_s_median']} s; cycles {c['cycle_s']}; "
                  f"saturation {c['saturation_veh_per_h_per_lane_median']} veh/h/lane ({len(rates)} discharges); "
                  f"zone cars {c['mean_zone_cars']} queue {c['mean_zone_queue']} green {c['mean_green']}")
    for a, m in meta["approaches"].items():
        print(f"{a}: v_ff {m['v_ff_mps']} m/s (p95 {m['speed_p95_mps']}), travel time {m['travel_time_s']} s, lag {m['lag_bins']} "
              f"bin(s); at 50 km/h {m['travel_time_50kmh_s']} s, lag {m['lag_bins_50kmh']}")
    T = max(len(x) for x in seqs)
    pad = lambda xs: np.stack([np.concatenate([x, np.full((T - len(x), x.shape[1]), np.nan)]) for x in xs]).astype(np.float32)
    lengths = np.array([len(x) for x in seqs])
    np.savez_compressed(os.path.join(work, "features.npz"), features=pad(seqs), features_50kmh=pad(alt), lengths=lengths,
                        keys=np.array(keys), feature_names=np.array(FEATURES))
    meta["keys"] = keys
    json.dump(meta, open(os.path.join(work, "features_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
