"""stats_b.py on invented runs with a known answer"""
import json, os, tempfile
import numpy as np
import stats_b as s
rng = np.random.default_rng(5)
A = {"none": "none/a", "recent": "r", "projection": "p", "dispersed": "q", "shared": "s", "ridge": "i", "compact": "c", "truth": "t", "models": [f"m{k}" for k in range(5)], "foundation": "f",
     "streets": ["s1", "s2", "s3", "s4"], "fm_streets": ["s1", "s2"], "cases": {"k1": ["x55", "x85"], "k2": ["x40", "x55"]}, "original": {k: f"o{k}" for k in ("none", "projection", "compact", "positions")}, "schedule": {k: f"S{k}" for k in ("none", "projection", "shared", "compact")}}
effect = {"none/a": 0, "r": -2, "p": -5, "q": -5, "s": -6, "i": -6, "c": -8, "t": -9, "f": -7, **{f"m{k}": -8 + .5 * (k - 2) for k in range(5)}, "onone": 2, "oprojection": -3, "ocompact": -4, "opositions": -5, "Snone": 1, "Sprojection": 0, "Sshared": 0, "Scompact": 0}
def run(arm, c, l, k, e):
    base = 20 + 10 * s.LOADS.index(l) if l in s.LOADS else 25; noise = np.random.default_rng(hash((c, l, k)) % 2**32).normal(0, 3)
    v = base + noise; d = v * (1 + (e + rng.normal(0, 4)) / 100) if arm != "none/a" else v
    g = {"delay": d, "delay_p95": 2 * d, "stopped": d / 2, "stops": 1.0, "vehicles": 10, "entered": 10, "arrived": 9}
    return {"arm": arm, "condition": c, "scenario": l, "seed": k, "after": {"all": g, "arterial": g, "cross": g}, "forecast_error": {"next_20s": 1.0}}
with tempfile.TemporaryDirectory() as t:
    W = lambda n, rows: open(os.path.join(t, n + ".jsonl"), "w").write("\n".join(map(json.dumps, rows)))
    W("main", [run(a, c, l, k, effect[a]) for a in ("none/a", "r", "p", "q", "s", "i", "c", "t") for c in A["streets"] for l in s.LOADS for k in range(12)])
    W("seeds", [run(a, c, l, k, effect[a]) for a in A["models"] for c in A["streets"] for l in s.LOADS for k in range(5)])
    W("cases", [run(a, c, l, k, effect[a]) for a in ("none/a", "p", "s", "i", "c", "t") for c, loads in A["cases"].items() for l in loads for k in range(8)])
    W("fm", [run(a, c, l, k, effect[a]) for a in ("none/a", "p", "s", "c", "f") for c in A["fm_streets"] for l in ("w55", "w85") for k in range(10)])
    W("standard_test", [dict(run("x", c, l, k, e), arm=f"{n}:{c}{l}") for n, e in (("fixed", 40), ("coord", 30), ("act", 15), ("mp", 60)) for c in A["streets"] for l in s.LOADS for k in range(6)])
    W("original", [run(a, c, l, k, effect[a]) for a in A["original"].values() for c in A["streets"] for l in s.LOADS for k in range(6)])
    W("schedule", [run(a, c, l, k, effect[a]) for a in A["schedule"].values() for c in A["streets"] for l in s.LOADS for k in range(6)])
    json.dump(A, open(os.path.join(t, "arms.json"), "w")); s.main(t, os.path.join(t, "arms.json"), os.path.join(t, "out.json")); r = json.load(open(os.path.join(t, "out.json")))
near = lambda x, y, tol: abs(x - y) < tol
P = {q["name"]: q for q in r["primary"]}
assert near(P["trained model minus projection"]["d"], -3, 1.2) and P["trained model minus projection"]["holm"] < 0.001 and not P["trained model minus projection"]["equivalent"]
assert near(P["trained model minus shared"]["d"], -2, 1.2)
assert near({q["name"]: q for q in r["against_none"]}["truth"]["d"], -9, 1.2) and len(r["by_load"]) == 10 and len(r["by_street"]) == 8
assert near(r["re_trained"][0]["d"], -8, 1.2) and 0.3 < r["re_trained"][0]["sd"] < 1.6
assert near({q["name"]: q for q in r["standard"]}["act minus look-ahead without a forecast"]["d"], 15, 2.5) and r["standard_best"]["s1|x40"][1] == "act"
assert near(r["foundation"][0]["d"], 1, 2.5) and all(len(r["cases"][k]) == 2 for k in r["cases"])
assert s.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
# size of the test and coverage of the interval without an effect
rng2, hit, cover = np.random.default_rng(1), 0, 0
s.B = 1000
for k in range(400):
    q = s.summary({(c, l): rng2.normal(rng2.normal(0, 0), 6, 10) for c in range(3) for l in range(2)}, np.random.default_rng(k)); hit += q["p"] < 0.05; cover += q["ci95"][0] < 0 < q["ci95"][1]
print(f"no effect: p < 0.05 in {hit / 4:.1f}% of 400 trials, the 95% interval holds the true value in {cover / 4:.1f}%")
print("all checks passed")
