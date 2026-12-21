"""Stage 0a (experiments/STAGE0.md): re-analysis of the stored campaign-B test runs, labelled post hoc. Seconds per vehicle first,
t intervals over the seven streets, mean cycle, main- and cross-street delay. Reads RD2002-exp/vast_results/campaign_b/test_extended.
    python stage0a.py > stage0a_out.md"""
import collections, json, math, os, statistics as st
T = os.path.join(os.environ.get("RUN_RESULTS", "vast_results"), "campaign_b", "test_extended")   # release copy: the authors' per-run results (not in this repository); was a workstation path
A = json.load(open(os.path.join(T, "arms.json"), encoding="utf-8"))
rows = [json.loads(l) for f in ("main.jsonl", "standard_test.jsonl") for l in open(os.path.join(T, f), encoding="utf-8")]
D = {(r["arm"], r["condition"], r["scenario"], r["seed"]): r for r in rows}
S, L = A["streets"], ["x40", "x55", "x70", "x85", "x100"]
SIG = {"six": 6}
dl = lambda r: r["after"]["all"]["delay"]
names = {"recent": "recent average", "projection": "projection", "dispersed": "dispersed", "shared": "shared plans", "ridge": "linear model", "compact": "transformer", "truth": "true positions"}
T975 = {6: 2.447}

def pairs(arm, ref, streets=S, levels=L):
    out = collections.defaultdict(list)
    for (a, s, l, k), r in D.items():
        if a == arm and s in streets and l in levels and (ref, s, l, k) in D:
            out[(s, l)].append(dl(r) - dl(D[(ref, s, l, k)]))
    return out

print("# Stage 0a: re-analysis of campaign B's test runs (post hoc)\n")
print("## Seconds per vehicle: forecast minus no forecast, by demand level (mean over streets of the mean over seeds)\n")
print("| Forecast | " + " | ".join(l[1:] + "%" for l in L) + " | all | t interval over streets (95%) |")
print("|---|" + "---|" * (len(L) + 2))
none = A["none"]
lv = {l: st.mean(st.mean(dl(D[(none, s, l, k)]) for k in range(201, 211)) for s in S) for l in L}
print("| none: delay (s) | " + " | ".join(f"{lv[l]:.1f}" for l in L) + " | | |")
for k, n in names.items():
    p = pairs(A[k], none)
    by_l = {l: st.mean(st.mean(p[(s, l)]) for s in S) for l in L}
    street = [st.mean([st.mean(p[(s, l)]) for l in L]) for s in S]
    m, sd = st.mean(street), st.stdev(street); h = T975[6] * sd / math.sqrt(len(street))
    print(f"| {n} | " + " | ".join(f"{by_l[l]:+.2f}" for l in L) + f" | {m:+.2f} | [{m - h:+.2f}, {m + h:+.2f}] |")
print("\n## Transformer minus shared plans, seconds per vehicle\n")
p = pairs(A["compact"], A["shared"])
by_l = {l: st.mean(st.mean(p[(s, l)]) for s in S) for l in L}
print(" | ".join(f"{l[1:]}%: {by_l[l]:+.2f} s" for l in L))
street = {s: st.mean([st.mean(p[(s, l)]) for l in L]) for s in S}
print("\nby street (mean over levels):", {s: round(v, 2) for s, v in street.items()})
lo = [st.mean([st.mean(p[(s, l)]) for l in ("x40", "x55", "x70")]) for s in S]
m, sd = st.mean(lo), st.stdev(lo); print(f"40-70%, t interval over streets: {m:+.3f} s [{m - T975[6]*sd/math.sqrt(7):+.3f}, {m + T975[6]*sd/math.sqrt(7):+.3f}]; SD between streets {sd:.3f} s")
print("\n## Mean cycle (s, whole hour, 3,600 x 2 x signals / greens)\n")
for k in ("none", "shared", "compact", "truth"):
    c = {l: st.mean(3600 * 2 * SIG.get(s, 4) / D[(A[k], s, l, kk)]["greens"] for s in S for kk in range(201, 211)) for l in L}
    print(f"- {names.get(k, k)}: " + ", ".join(f"{l[1:]}% {v:.1f}" for l, v in c.items()))
print("\n## Main-street and cross-street delay (s), seeds 201-210\n")
cls = collections.defaultdict(lambda: collections.defaultdict(list))
for (a, s, l, k), r in D.items():
    if k <= 210:
        key = next((n for kk, n in [("none", "none")] + list(names.items()) if a == A.get(kk)), None) or a.split(":")[0]
        for c in ("arterial", "cross"):
            if c in r["after"]: cls[(key, c)][l].append(r["after"][c]["delay"])
for key in ["none", "shared plans", "transformer", "true positions", "fixed", "coord"]:
    if (key, "arterial") in cls:
        print(f"- {key}: " + "; ".join(f"{l[1:]}% {st.mean(cls[(key, "arterial")][l]):.1f}/{st.mean(cls[(key, 'cross')][l]):.1f}" for l in L if cls[(key, "arterial")][l]))
