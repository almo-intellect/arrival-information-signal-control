"""Development runs: mean delay (s per vehicle, with the time waiting to enter) by arm and load, over streets and seeds. python dev_read2.py <files...>"""
import collections, json, sys
import numpy as np
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f, encoding="utf-8")]
cells = collections.defaultdict(dict)
for r in rows: cells[(r["condition"], r["scenario"], r["seed"])][r["arm"]] = r
arms = list(dict.fromkeys(r["arm"] for r in rows)); loads = sorted({r["scenario"] for r in rows}, key=lambda x: (len(x), x)); streets = list(dict.fromkeys(r["condition"] for r in rows))
for name, get in (("delay", lambda r: r["after"]["all"]["delay"]), ("wait", lambda r: r["wait_after"])):
    print(f"\n{name}: % change against none/h20/w1/- (mean of paired cells); by load {loads}, by street {streets}")
    table = []
    for a in arms:
        d = {k: 100 * (get(c[a]) / get(c["none/h20/w1/-"]) - 1) for k, c in cells.items() if a in c and "none/h20/w1/-" in c}
        if d: table.append((np.mean(list(d.values())), a, [np.mean([v for k, v in d.items() if k[1] == l]) for l in loads], [np.mean([v for k, v in d.items() if k[0] == s]) for s in streets], len(d)))
    for m, a, byload, bystreet, n in sorted(table):
        print(f"  {a:28} {m:+6.1f}  | " + " ".join(f"{x:+6.1f}" for x in byload) + "  | " + " ".join(f"{x:+6.1f}" for x in bystreet) + f"  n={n}")
