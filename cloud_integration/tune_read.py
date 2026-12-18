"""Best setting per forecast on the tuning runs: lowest mean over cells of delay / delay of none/h20/w1/- in the same run; only complete arms count. python tune_read.py <tune.jsonl> [reference arm]"""
import collections, json, sys
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]; ref = sys.argv[2] if len(sys.argv) > 2 else "none/h20/w1/-"
cells = collections.defaultdict(dict)
for r in rows: cells[(r["condition"], r["scenario"], r["seed"])][r["arm"]] = r["after"]["all"]["delay"]
loads = sorted({k[1] for k in cells}, key=lambda x: (len(x), x)); total = sum(ref in c for c in cells.values()); kinds = collections.defaultdict(list)
for a in dict.fromkeys(r["arm"] for r in rows):
    d = {k: 100 * (c[a] / c[ref] - 1) for k, c in cells.items() if a in c and ref in c}
    if d: kinds[a.split("/")[0]].append((np.mean(list(d.values())), a, len(d), [np.mean([v for k, v in d.items() if k[1] == l]) if any(k[1] == l for k in d) else np.nan for l in loads]))
print(f"{total} cells with the reference; change of delay in %, by load {loads}")
for k, v in kinds.items():
    for m, a, n, by in sorted(v)[:9 if len(sys.argv) > 3 else 4]: print(f"  {a:34} {m:+6.2f}  n={n:3}  " + " ".join(f"{x:+6.1f}" for x in by))
