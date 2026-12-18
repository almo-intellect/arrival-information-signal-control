"""Numbers for the corrected text of the short paper that are not in Tables 3 to 9; every one is recomputed here from the raw runs with the
functions of stats_b.py. Comparisons not named in the protocol are descriptive.   python numbers_for_text.py <test_extended folder>"""
import collections, json, os, sys
import numpy as np
import stats_b as s
T = sys.argv[1]; A = json.load(open(os.path.join(T, "arms.json"))); R = lambda n: s.read(os.path.join(T, n + ".jsonl"))
main, none, S, L = R("main"), A["none"], A["streets"], s.LOADS
out = {}
def summ(runs, x, y, streets=S, loads=L):
    q = s.summary(s.cells(runs, x, y, none, streets, loads)); return {"d": round(q["d"], 3), "ci95": np.round(q["ci95"], 3).tolist(), "ci90": np.round(q["ci90"], 3).tolist(), "equivalent": q["equivalent"], "p": q["p"], "runs": q["runs"]}
# 1. transformer minus shared plans by level, with 90% intervals (planned secondary family "by_load"; equivalence per level is descriptive)
out["transformer_minus_shared_by_level"] = {l: summ(main, A["compact"], A["shared"], loads=[l]) for l in L}
out["transformer_minus_shared_40_70"] = summ(main, A["compact"], A["shared"], loads=["x40", "x55", "x70"])
out["transformer_minus_shared_40_85"] = summ(main, A["compact"], A["shared"], loads=["x40", "x55", "x70", "x85"])
# 2. seconds per vehicle: delay without a forecast by level; 2 points in s; the primary difference in s (mean of cell means)
base = {l: float(np.mean([s.delay(r) for q, r in main.items() if q[0] == none and q[2] == l])) for l in L}
out["delay_none_by_level"] = {l: round(v, 2) for l, v in base.items()}
out["two_points_in_s"] = {l: round(0.02 * v, 2) for l, v in base.items()} | {"mean": round(0.02 * np.mean(list(base.values())), 2)}
cells = collections.defaultdict(list)
for (a, c, l, k), r in main.items():
    if a in (A["compact"], A["shared"]) and (A["shared" if a == A["compact"] else "compact"], c, l, k) in main and a == A["compact"]:
        cells[(c, l)].append(s.delay(r) - s.delay(main[(A["shared"], c, l, k)]))
out["transformer_minus_shared_in_s"] = round(float(np.mean([np.mean(v) for v in cells.values()])), 3)
# 3. main street and cross street by level and arm; share of cross-street vehicles
arms = ("none", "recent", "projection", "dispersed", "shared", "ridge", "compact", "truth")
out["main_cross_by_level"] = {k: {l: [round(float(np.mean([s.delay(r, g) for q, r in main.items() if q[0] == A[k] and q[2] == l])), 1) for g in ("arterial", "cross")] for l in L} for k in arms}
out["cross_share"] = round(float(np.mean([r["after"]["cross"]["vehicles"] / r["after"]["all"]["vehicles"] for q, r in main.items() if q[0] == none])), 3)
out["cross_share_by_street"] = {c: round(float(np.mean([r["after"]["cross"]["vehicles"] / r["after"]["all"]["vehicles"] for q, r in main.items() if q[0] == none and q[1] == c])), 3) for c in S}
# 4. waiting per vehicle and signal passage (the measure of the earlier experiments), after the warm-up: each arm against none
def wsumm(x):
    c = {}
    for cc in S:
        for l in L:
            ks = sorted(k for (a, c2, l2, k) in main if a == x and c2 == cc and l2 == l and (none, cc, l, k) in main)
            if ks: c[(cc, l)] = np.array([100 * (main[(x, cc, l, k)]["wait_after"] / main[(none, cc, l, k)]["wait_after"] - 1) for k in ks])
    q = s.summary(c); return {"d": round(q["d"], 2), "ci95": np.round(q["ci95"], 2).tolist()}
out["waiting_per_signal_vs_none_pct"] = {k: wsumm(A[k]) for k in arms if k != "none"}
# 5. bias of the forecasts over the next 20 s by level
out["bias_20s_by_level"] = {k: {l: round(float(np.mean([r["forecast_error"]["bias_20s"] for q, r in main.items() if q[0] == A[k] and q[2] == l])), 3) for l in L} for k in arms if k != "none"}
out["error_20s_by_level"] = {k: {l: round(float(np.mean([r["forecast_error"]["next_20s"] for q, r in main.items() if q[0] == A[k] and q[2] == l])), 3) for l in L} for k in arms if k != "none"}
# 6. true positions against the transformer by street; cells where they were worse
out["truth_minus_transformer_by_street"] = {c: summ(main, A["truth"], A["compact"], streets=[c]) for c in S}
cl = s.cells(main, A["truth"], A["compact"], none, S, L); out["truth_worse_cells"] = int(sum(v.mean() > 0 for v in cl.values())); out["cells"] = len(cl)
# 7. faults: transformer minus shared plans on the intact reference street at 55 and 85%, seeds 201 to 210
ten = {k: v for k, v in main.items() if k[3] <= 210}
out["intact_reference_55_85_transformer_minus_shared"] = summ(ten, A["compact"], A["shared"], streets=["base"], loads=["x55", "x85"])
cases = R("cases")
out["faults_transformer_minus_shared"] = {c: summ(cases, A["compact"], A["shared"], streets=[c], loads=["x55", "x85"]) for c in ("miss20", "far_dead")}
# 8. standard control: throughput and delay by street type at 100% (seeds 201 to 210)
st = {}
for (a, c, l, k), r in R("standard_test").items():
    st[(a.split(":")[0], c, l, k)] = r
both = {**ten, **st}
def at(a, l, f):
    rows = [r for q, r in both.items() if q[0] == a and q[2] == l and q[3] <= 210]; return round(float(np.mean([f(r) for r in rows])), 1), len(rows)
out["at_100"] = {k: {"finished": at(a, "x100", lambda r: r["after"]["all"]["arrived"]), "entered": at(a, "x100", lambda r: r["after"]["all"]["entered"]), "main": at(a, "x100", lambda r: s.delay(r, "arterial")), "cross": at(a, "x100", lambda r: s.delay(r, "cross"))}
                 for k, a in (("fixed", "fixed"), ("coord", "coord"), ("none", none), ("transformer", A["compact"]), ("shared", A["shared"]))}
# 9. Table 7 consistency: look-ahead rows on seeds 201 to 210 only
out["lookahead_vs_none_seeds_201_210"] = {k: summ(ten, A[k], none) for k in ("projection", "shared", "compact")}
# 10. schedule-driven control: by level with intervals, against its own controller without a forecast
sch = {**main, **R("schedule")}
out["schedule_by_level"] = {k: {l: summ(sch, A["schedule"][k], A["schedule"]["none"], loads=[l]) for l in L} for k in ("projection", "shared", "compact")}
out["schedule_transformer_minus_shared"] = summ(sch, A["schedule"]["compact"], A["schedule"]["shared"])
# 11. the earlier controller
old = {**main, **R("original")}
out["earlier_positions_minus_projection"] = summ(old, A["original"]["positions"], A["original"]["projection"])
out["earlier_positions_minus_transformer"] = summ(old, A["original"]["positions"], A["original"]["compact"])
out["earlier_by_level_vs_own_none"] = {k: {l: round(s.summary(s.cells(old, A["original"][k], A["original"]["none"], none, S, [l]))["d"], 2) for l in L} for k in ("projection", "compact", "positions")}
# 12. the 1-s projection (added after the review), when present
p1 = s.read(os.path.join(T, "..", "test", "projection1s.jsonl"))
if p1:
    arm = "projection1s/h60/w0.5/aydt4"; m1 = {**ten, **{k: v for k, v in p1.items() if k[0] == arm}}
    same = [abs(p1[k]["after"]["all"]["delay"] - main[k]["after"]["all"]["delay"]) < 1e-9 for k in p1 if k[0] != arm and k in main]
    out["projection1s"] = {"repeat_of_test_runs_identical": f"{sum(same)} of {len(same)}", "runs": sum(1 for k in p1 if k[0] == arm),
                           "vs_none": summ(m1, arm, none), "minus_projection": summ(m1, arm, A["projection"]), "shared_minus_projection1s": summ(m1, A["shared"], arm),
                           "transformer_minus_projection1s": summ(m1, A["compact"], arm), "minus_projection_by_level": {l: summ(m1, arm, A["projection"], loads=[l])["d"] for l in L},
                           "shared_minus_projection1s_by_level": {l: summ(m1, A["shared"], arm, loads=[l])["d"] for l in L},
                           "error_20s": round(float(np.mean([r["forecast_error"]["next_20s"] for k, r in p1.items() if k[0] == arm])), 3)}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "numbers_for_text.json"), "w"), indent=1)
print(json.dumps(out, indent=0)[:200], "... written")

# 13. the result under two other measures (descriptive): time standing still per trip (tripinfo waitingTime, same vehicles as the delay) and halting
#     time per vehicle and signal passage after the warm-up (the measure of the earlier experiments); points as Eq. (3) with that measure
def msumm(runs, x, y, value, loads=L):
    c = {}
    for cc in S:
        for l in loads:
            ks = sorted(k for (a, c2, l2, k) in runs if a == x and c2 == cc and l2 == l and (y, cc, l, k) in runs and (none, cc, l, k) in runs)
            if ks: c[(cc, l)] = np.array([100 * (value(runs[(x, cc, l, k)]) - value(runs[(y, cc, l, k)])) / value(runs[(none, cc, l, k)]) for k in ks])
    q = s.summary(c); return {"d": round(q["d"], 2), "ci95": np.round(q["ci95"], 2).tolist(), "ci90": np.round(q["ci90"], 2).tolist(), "equivalent": q["equivalent"]}
measures = {"stopped": lambda r: r["after"]["all"]["stopped"], "per_signal": lambda r: r["wait_after"]}
out["other_measures"] = {m: {"vs_none": {k: msumm(main, A[k], none, f) for k in arms if k != "none"},
                             "transformer_minus_shared": msumm(main, A["compact"], A["shared"], f), "transformer_minus_projection": msumm(main, A["compact"], A["projection"], f),
                             "transformer_minus_shared_by_level": {l: msumm(main, A["compact"], A["shared"], f, [l])["d"] for l in L},
                             "level_none_s": {l: round(float(np.mean([f(r) for q, r in main.items() if q[0] == none and q[2] == l])), 2) for l in L}} for m, f in measures.items()}
out["stops_per_trip"] = {k: round(float(np.mean([r["after"]["all"]["stops"] for q, r in ten.items() if q[0] == A[k]])), 3) for k in arms}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "numbers_for_text.json"), "w"), indent=1)
print("other measures added")
