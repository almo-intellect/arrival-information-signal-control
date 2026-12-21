"""
Invented runs with known effects, to test stats_c.py and the tables before any Stage-1 or Stage-2 result is read. Nothing here is a result.

    python fake_runs_c.py <layout.json> <out folder> [first seed] [last seed]

Delay of a run (s per vehicle) = base(street, level) + common seed effect (the same for every arm: runs are paired by seed)
                               + EFFECT[policy][information][band] + optional street deviation + independent noise of the run.
Arms whose name starts with TODO: or TUNE: are written under a stand-in name "<policy>|<information>" so the plumbing can be tested.
"""
import json
import os
import sys
import zlib

import numpy as np

# true differences from (P0, none) in seconds per vehicle, by band; negative = less delay
EFFECT = {
    "P0": {"none": (0.0, 0.0), "projection1s": (-0.8, -0.5), "shared": (-1.3, 1.0), "compact": (-1.3, -0.5), "nolink": (-0.8, -0.4), "general": (-1.3, -0.5),
           "cv10": (-0.3, 0.0), "cv25": (-0.7, 0.2), "cv50": (-1.0, 0.4), "truth": (-1.6, 0.5), "oracle": (-1.7, -1.0)},
    "P1": {"none": (0.0, -4.0), "projection1s": (-0.8, -5.0), "shared": (-1.3, -6.0), "compact": (-1.3, -6.5), "nolink": (-0.8, -5.0),
           "cv25": (-0.7, -5.5), "truth": (-1.6, -7.0), "oracle": (-1.7, -7.5)},
    "P2": {"none": (0.1, -10.0), "shared": (-1.2, -11.0), "compact": (-1.2, -11.5), "truth": (-1.5, -12.0), "oracle": (-1.6, -12.5)},
    "P3": {"none": (0.5, -2.0), "projection1s": (-0.2, -2.5), "shared": (-0.6, -3.0), "compact": (-0.6, -3.0), "truth": (-0.9, -3.5)},
    "P4": {"none": (0.3, -1.0), "projection1s": (-0.4, -1.5), "shared": (-0.8, -2.0), "compact": (-0.8, -2.0), "truth": (-1.1, -2.5)},
}
STANDARD = {"tod_fixed": (-0.5, -3.0), "tod_coord": (-0.7, -3.5), "known_fixed": (-1.5, -6.0)}
NOISE = {"x40": 0.3, "x55": 0.35, "x70": 0.45, "x85": 1.0, "x100": 1.5}   # s, SD of a run's own noise (differences: x sqrt(2))


def band(level):
    return 0 if int(level[1:]) <= 70 else 1


def effect(policy, info, level):
    return EFFECT[policy][info][band(level)] if policy in EFFECT and info in EFFECT[policy] else STANDARD[info][band(level)]


def stable(*key):
    return np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode()))


def run(arm, street, level, seed, true, het=0.0, noise=None, rng=None, signals=4):
    base = 18 + 0.02 * int(level[1:]) ** 1.9 + stable("street", street).normal(0, 2)
    common = stable("seed", street, level, seed).normal(0, 2)
    rng = rng if rng is not None else stable("run", arm, street, level, seed)
    dev = het * stable("dev", arm, street).normal(0, 1)
    d = base + common + true + dev + rng.normal(0, (noise or NOISE)[level])
    cycle = 40 + 0.3 * int(level[1:])
    g = lambda f: {"delay": d * f, "delay_p95": 2.5 * d * f, "stopped": 0.5 * d * f, "stops": 0.9, "vehicles": 5000, "entered": 5000, "arrived": 4900}
    return {"arm": arm, "condition": street, "scenario": level, "seed": seed, "after": {"all": g(1.0), "arterial": g(1.2), "cross": g(0.8)},
            "statistics": {"teleports_total": 0}, "greens": int(round(2 * 3600 * signals / cycle)), "forecast_error": None if arm.startswith("none") else {"next_20s": 1.0}}


def name(A, policy, info):
    a = A["policies"][policy][info]
    return a if not a.startswith(("TODO:", "TUNE:")) else f"{policy}|{info}"


def stand_in(A):
    """The layout with every placeholder replaced by its stand-in name"""
    B = json.loads(json.dumps(A))
    for p, d in B["policies"].items():
        for i in d:
            d[i] = name(A, p, i)
    B["standard"] = {k: (a if not a.startswith(("TODO:", "TUNE:")) else f"std|{k}") for k, a in A.get("standard", {}).items()}
    return B


def make_runs(A, seeds, het=0.0, streets=None, levels=None):
    """{key: run} for every arm of the layout (placeholders under stand-in names)"""
    B = stand_in(A); out = {}
    for p, d in B["policies"].items():
        for i, a in d.items():
            if p in EFFECT and i in EFFECT[p]:
                for c in streets or B["streets"]:
                    for l in levels or B["levels"]:
                        for s in seeds:
                            out[(a, c, l, s)] = run(a, c, l, s, effect(p, i, l), het, signals=B.get("signals", {}).get(c, 4))
    for k, a in B.get("standard", {}).items():
        if k in STANDARD:
            for c in streets or B["streets"]:
                for l in levels or B["levels"]:
                    for s in seeds:
                        out[(a, c, l, s)] = run(a, c, l, s, effect(None, k, l), het)
    return out, B


if __name__ == "__main__":
    A, folder = json.load(open(sys.argv[1])), sys.argv[2]
    first, last = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (401, 410)
    os.makedirs(folder, exist_ok=True)
    runs, B = make_runs(A, range(first, last + 1))
    with open(os.path.join(folder, "fake.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(r) for r in runs.values()))
    json.dump(B, open(os.path.join(folder, "layout_stand_in.json"), "w"), indent=1)
    print(f"{len(runs)} invented runs written to {folder} (layout with stand-in names: layout_stand_in.json)")
