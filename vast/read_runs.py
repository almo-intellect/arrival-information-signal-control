"""python read_runs.py <file.jsonl>: one line per run"""
import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l); a = r["after"]; g = lambda k: a.get(k, {}).get("delay", float("nan"))
    print(f"{r['arm']:28}{r['condition']:13}{r['scenario']:9}{r['seed']:4} delay {g('all'):6.1f} main {g('arterial'):6.1f} cross {g('cross'):6.1f} turning {g('turning'):6.1f} vehicles {a['all']['vehicles']:5d} not entered {a['all']['vehicles'] - a['all']['entered']:4d}  {r['seconds']} s")
