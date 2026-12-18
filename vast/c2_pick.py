"""Chronos-2's setting by the rule of CAMPAIGN_B.md section 10 (as for Timestral): only cells complete for all nine settings count; first the
weight with the lowest mean change of delay over the three horizons, then the horizon with the lowest mean at that weight. Writes the test jobs."""
import json, sys
import numpy as np
B = "/workspace/out/b"; REF = "none/h40/w1/aydt3"
rows = {}
for f in ("tune_fm", "tune_c2_a", "tune_c2_b"):
    for line in open(f"{B}/{f}.jsonl"):
        r = json.loads(line); rows.setdefault(f, {})[(r["arm"], r["condition"], r["scenario"], r["seed"])] = r["after"]["all"]["delay"]
ref = {k: v for k, v in rows["tune_fm"].items() if k[0] == REF}
again = rows["tune_c2_a"].get((REF, "base", "w55", 101)); first = ref.get((REF, "base", "w55", 101))
print("environment check, reference run repeated in the new environment:", again, "against", first, "identical" if again == first else "DIFFERENT")
if again != first:
    sys.exit("the new environment does not repeat the reference run; stopped")
c2 = {**rows["tune_c2_a"], **rows["tune_c2_b"]}
H = (("h25", "aydt2"), ("h40", "aydt3"), ("h60", "aydt4")); W = ("0.5", "0.7", "1")
arms = [f"chronos2/{h}/w{w}/{o}" for h, o in H for w in W]
cells = [(c, l, 101) for c in ("base", "long", "slow", "fast") for l in ("w55", "w85")]
missing = [(a, *k) for a in arms for k in cells if (a, *k) not in c2]
if missing:
    sys.exit(f"incomplete: {len(missing)} runs missing, e.g. {missing[:3]}")
val = {a: float(np.mean([100 * (c2[(a, *k)] / ref[(REF, *k)] - 1) for k in cells])) for a in arms}
for h, o in H:
    print(h, " ".join(f"w{w}: {val[f'chronos2/{h}/w{w}/{o}']:+6.2f}" for w in W))
byw = {w: float(np.mean([val[f"chronos2/{h}/w{w}/{o}"] for h, o in H])) for w in W}; w = min(byw, key=byw.get)
arm = min((f"chronos2/{h}/w{w}/{o}" for h, o in H), key=val.get)
print("mean by weight:", {k: round(v, 2) for k, v in byw.items()}, "-> weight", w, "->", arm, f"({val[arm]:+.2f}%)")
jobs = [(arm, s, l, k) for k in range(201, 211) for s in ("base", "long", "slow", "fast") for l in ("w55", "w70", "w85", "w100")]
json.dump(jobs, open(f"{B}/test/test_c2.json", "w")); json.dump({"setting": arm, "by_setting": val, "by_weight": byw}, open(f"{B}/c2_pick.json", "w"), indent=1)
plan = [p for p in json.load(open(f"{B}/plan.json")) if p["file"] != "fm_c2"] + [{"file": "fm_c2", "total": len(jobs), "label": "Chronos-2 test"}]
json.dump(plan, open(f"{B}/plan.json", "w")); print(len(jobs), "test jobs written")
