"""
Test runs of campaign B (experiments/CAMPAIGN_B.md): seeds 201 to 220, never used before.  python test_jobs.py <arms.json> <standard_best.json> <out folder>

main       every forecast on seven streets and five demand levels; seeds 201-220 for none, projection, shared, trained model, true positions, 201-210 for the others
seeds      the five re-trained models, seeds 201-205
cases      faulty loops (55 and 85% of capacity) and turning traffic (40 and 55%), seeds 201-210
standard   the standard controllers with the best setting found for each street and demand level, seeds 201-210
original   the controller of the first campaign, seeds 201-210
schedule   schedule-driven control, seeds 201-210
fm         the foundation model and the references after an hour of earlier traffic, four streets, 55 and 85%, seeds 201-210
"""
import json, os, sys
A, best, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
S, L, ten, twenty = A["streets"], ["x40", "x55", "x70", "x85", "x100"], range(201, 211), range(201, 221)
grid = lambda arms, streets, loads, seeds: [(a, s, l, k) for k in seeds for a in arms for s in streets for l in loads]
jobs = {
    "main": grid([A[k] for k in ("none", "projection", "shared", "compact", "truth")], S, L, twenty) + grid([A[k] for k in ("recent", "dispersed", "ridge")], S, L, ten),
    "seeds": grid(A["models"], S, L, range(201, 206)),
    "cases": [j for c, loads in A["cases"].items() for j in grid([A[k] for k in ("none", "projection", "shared", "ridge", "compact", "truth")], [c], loads, ten)],
    "original": grid(list(A["original"].values()), S, L, ten),
    "schedule": grid(list(A["schedule"].values()), S, L, ten),
}
if all(len(v) == 4 for v in best.values()) and len(best) == len(S) * len(L):   # the standard controllers' tuning is complete
    jobs["standard_test"] = [(best[f"{s}|{l}"][k]["arm"], s, l, seed) for seed in ten for s in S for l in L for k in ("act", "mp", "fixed", "coord")]
if len(sys.argv) > 4:                 # only the parts named
    jobs = {k: v for k, v in jobs.items() if k in sys.argv[4:]}
if "foundation" in A:   # known once the foundation model's tuning is complete
    jobs = {"fm": grid([A[k] for k in ("none", "projection", "shared", "compact", "foundation")], A["fm_streets"], ["w55", "w85"], ten)}
plan = []
for name, j in jobs.items():
    json.dump(j, open(os.path.join(out, f"test_{name}.json"), "w")); plan.append({"file": name, "total": len(j), "label": name}); print(name, len(j))
json.dump(plan, open(os.path.join(out, "test_plan_" + "_".join(jobs) + ".json"), "w")); print("total", sum(len(j) for j in jobs.values()))
