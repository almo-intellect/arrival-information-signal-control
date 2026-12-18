"""Which of the older stored runs does the campaign's code reproduce to the last digit?
   python stored_vs_new.py <runs.jsonl>  ->  results/stored_vs_new.json"""
import collections, json, os, sys
STORED = os.environ.get("STORED_RUNS", "generalization_runs.json")  # runs stored by the earlier version of the code
TIME = "visu_arterial_general.pth@2026-09-19T00:01:18"
ARMS = {("network", "optimizer", ""): "none/h20", ("network", "tracked", ""): "positions/h25/w1", ("network", "teacher", "w0.5"): "positions/h25/w0.5",
        ("condition", "visu", TIME): "compact/h25/w0.5", ("condition", "visu", TIME + "+check2"): "compact+check/h25/w0.5"}
old, new = json.load(open(STORED, encoding="utf-8")), {}
for l in open(sys.argv[1], encoding="utf-8"):
    if l.strip():
        r = json.loads(l); new[(r["arm"], r["condition"], r["scenario"], r["seed"])] = r
out = collections.defaultdict(lambda: collections.defaultdict(list))
for k, v in old.items():
    kind, name, controller, sc, seed, *tag = k.split("|")
    arm = ARMS.get((kind, controller, "|".join(tag)))
    n = new.get((arm, name, sc, int(seed))) if arm else None
    if n:
        out[arm][name].append((sc, int(seed), v["wait"], n["wait"]))
order = ["base", "short", "long", "slow", "fast", "mixed", "six", "miss20", "far_dead", "turns20", "turns35", "mixed_turns", "cross1_turns", "wide_turns"]
res = {}
for arm, rows in out.items():
    res[arm] = {c: {"runs": len(rows[c]), "identical": sum(a == b for _, _, a, b in rows[c]), "largest_difference_s": max(abs(a - b) for _, _, a, b in rows[c]),
                    "mean_stored": sum(a for _, _, a, _ in rows[c]) / len(rows[c]), "mean_new": sum(b for _, _, _, b in rows[c]) / len(rows[c])} for c in order if c in rows}
    print(arm); [print(f"   {c:13} {r['identical']:2} of {r['runs']} identical, largest difference {r['largest_difference_s']:.4f} s, mean {r['mean_stored']:.3f} -> {r['mean_new']:.3f}") for c, r in res[arm].items()]
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "stored_vs_new.json"), "w"), indent=1)
flat = [(c, r) for d in res.values() for c, r in d.items()]
no_turn = [r for c, r in flat if c in order[:7] + ["far_dead"]]
print("without turning or missed counts:", sum(r["identical"] for r in no_turn), "of", sum(r["runs"] for r in no_turn), "| missed counts:", [(r["identical"], r["runs"]) for c, r in flat if c == "miss20"], "| turning:", sum(r["identical"] for c, r in flat if "turns" in c), "of", sum(r["runs"] for c, r in flat if "turns" in c))
