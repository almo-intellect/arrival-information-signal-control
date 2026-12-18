"""Development runs: mean delay per vehicle (s) and waiting per signal (s) by arm. python dev_read.py <file.jsonl> [measure]"""
import collections, json, sys
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]; what = sys.argv[2] if len(sys.argv) > 2 else "both"
get = {"delay": lambda r: r["after"]["all"]["delay"], "wait": lambda r: r["wait_after"]}
cells = collections.defaultdict(dict)
for r in rows: cells[(r["condition"], r["scenario"], r["seed"])][r["arm"]] = r
arms = list(dict.fromkeys(r["arm"] for r in rows)); streets = list(dict.fromkeys(r["condition"] for r in rows)); loads = list(dict.fromkeys(r["scenario"] for r in rows))
ref = "none/h20/w1/-"
for m in (["wait", "delay"] if what == "both" else [what]):
    print(f"\n{m}: change against {ref} in % (mean over paired runs); columns {[f'{s}:{l}' for s in streets for l in loads]}")
    kinds = list(dict.fromkeys(a.split('/')[0] for a in arms))
    for k in kinds:
        for a in [x for x in arms if x.split('/')[0] == k]:
            v = []
            for s in streets:
                for l in loads:
                    d = [100 * (get[m](c[a]) / get[m](c[ref]) - 1) for (cs, cl, _), c in cells.items() if cs == s and cl == l and a in c and ref in c]
                    v.append(np.mean(d) if d else np.nan)
            print(f"  {a:28}" + " ".join(f"{x:+6.1f}" for x in v) + f"   mean {np.nanmean(v):+6.1f}")
