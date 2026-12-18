"""The foundation model's setting by the rule of the protocol: only development seeds complete for all nine settings count; first the weight with the
lowest mean over the three horizons, then the horizon with the lowest mean at that weight.  python tune_fm_pick.py <tune_fm.jsonl>"""
import collections, json, sys
import numpy as np
cells = collections.defaultdict(dict)
for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line); cells[(r["condition"], r["scenario"], r["seed"])][r["arm"]] = r["after"]["all"]["delay"]
ref = "none/h40/w1/aydt3"; H = (("h25", "aydt2"), ("h40", "aydt3"), ("h60", "aydt4")); W = ("0.5", "0.7", "1")
arms = [f"timestral-123M/{h}/w{w}/{o}" for h, o in H for w in W]
seeds = sorted({k[2] for k in cells}); streets = sorted({k[0] for k in cells}); loads = sorted({k[1] for k in cells})
full = [s for s in seeds if all(all(a in cells.get((c, l, s), {}) for a in arms + [ref]) for c in streets for l in loads)]
print("complete seeds:", full, "of", seeds, "| cells per seed:", len(streets) * len(loads))
use = [k for k in cells if k[2] in full]
val = {a: float(np.mean([100 * (cells[k][a] / cells[k][ref] - 1) for k in use])) for a in arms}
for h, o in H: print(h, " ".join(f"w{w}: {val[f'timestral-123M/{h}/w{w}/{o}']:+6.2f}" for w in W))
byw = {w: np.mean([val[f"timestral-123M/{h}/w{w}/{o}"] for h, o in H]) for w in W}; w = min(byw, key=byw.get)
best = min((f"timestral-123M/{h}/w{w}/{o}" for h, o in H), key=val.get)
print("mean by weight:", {k: round(float(v), 2) for k, v in byw.items()}, "-> weight", w, "->", best, f"({val[best]:+.2f}% against the controller without a forecast, {len(use)} runs)")
