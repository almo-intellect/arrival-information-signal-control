"""Invented runs with the real arm names, to test tables and figures before any test result is read.  python fake_runs.py <arms.json> <standard_best.json> <out folder>"""
import json, os, sys, zlib
import numpy as np
import stats_b as s
A, best, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
A.setdefault("foundation", "timestral-123M/h40/w0.7/aydt3"); A.setdefault("chronos2", "chronos2/h40/w0.7/aydt3"); os.makedirs(out, exist_ok=True); json.dump(A, open(os.path.join(out, "arms.json"), "w"))
rng = np.random.default_rng(3)
effect = {A["none"]: 0, A["recent"]: -1, A["projection"]: -3, A["dispersed"]: -3, A["shared"]: -5, A["ridge"]: -4, A["compact"]: -6, A["truth"]: -7, A["foundation"]: -5, A["chronos2"]: -4.5, **{m: -6 + .4 * (k - 2) for k, m in enumerate(A["models"])},
          **dict(zip(A["original"].values(), (3, -1, -2, -3))), **dict(zip(A["schedule"].values(), (1, 0, 0, -1)))}
def run(arm, c, l, k, e):
    base = 18 + 0.02 * int(l[1:]) ** 1.9; v = base + np.random.default_rng(zlib.crc32(f"{c}{l}{k}".encode())).normal(0, 2)
    d = v * (1 + (e + rng.normal(0, 4)) / 100) if arm != A["none"] else v
    g = lambda f: {"delay": d * f, "delay_p95": 2.5 * d * f, "stopped": d * f / 2, "stops": 0.9, "vehicles": 5000, "entered": 5000, "arrived": 4900}
    return {"arm": arm, "condition": c, "scenario": l, "seed": k, "after": {"all": g(1), "arterial": g(1.2), "cross": g(0.8)}, "forecast_error": None if arm.startswith(("none", "fixed", "coord", "act", "mp")) else {"next_20s": 1.0 - e / 20}}
W = lambda n, rows: open(os.path.join(out, n + ".jsonl"), "w").write("\n".join(map(json.dumps, rows)))
S, L = A["streets"], s.LOADS
W("main", [run(A[a], c, l, k, effect[A[a]]) for a in ("none", "projection", "shared", "compact", "truth") for c in S for l in L for k in range(201, 221)] + [run(A[a], c, l, k, effect[A[a]]) for a in ("recent", "dispersed", "ridge") for c in S for l in L for k in range(201, 211)])
W("seeds", [run(a, c, l, k, effect[a]) for a in A["models"] for c in S for l in L for k in range(201, 206)])
W("cases", [run(A[a], c, l, k, effect[A[a]]) for a in ("none", "projection", "shared", "ridge", "compact", "truth") for c, loads in A["cases"].items() for l in loads for k in range(201, 211)])
W("fm", [run(A[a], c, l, k, effect[A[a]]) for a in ("none", "projection", "shared", "compact", "foundation") for c in A["fm_streets"] for l in ("w55", "w85") for k in range(201, 211)])
W("fm_more", [run(A[a], c, l, k, effect[A[a]]) for a in ("none", "projection", "shared", "compact", "foundation") for c in A["fm_streets"] for l in ("w70", "w100") for k in range(201, 211)])
W("fm_c2", [run(A["chronos2"], c, l, k, effect[A["chronos2"]]) for c in A["fm_streets"] for l in ("w55", "w70", "w85", "w100") for k in range(201, 211)])
W("standard_test", [run(best[f"{c}|{l}"][n]["arm"], c, l, k, e) for n, e in (("fixed", 8), ("coord", 7), ("act", 12), ("mp", 60)) for c in S for l in L for k in range(201, 211)])
W("original", [run(a, c, l, k, effect[a]) for a in A["original"].values() for c in S for l in L for k in range(201, 211)])
W("schedule", [run(a, c, l, k, effect[a]) for a in A["schedule"].values() for c in S for l in L for k in range(201, 211)])
print("invented runs written to", out)
