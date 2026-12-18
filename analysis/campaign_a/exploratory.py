"""Comparisons that are not in the protocol; they were added after campaign A's results had been read. python exploratory.py <runs.jsonl>"""
import json, os, sys
import stats as s
runs = s.Runs(sys.argv[1]); out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
json.dump({a: s.family(runs, [(a, "pressure")], s.STREETS) for a in (s.COMPACT, s.PROJECTION)}, open(os.path.join(out, "exploratory_pressure.json"), "w"), indent=1)
json.dump({"near_perfect": {c: s.compare(runs, "replay-exact/h25/w0.5", s.COMPACT, c) for c in ("base", "long", "slow")},
           "weights": {v: {w: s.compare(runs, f"replay-{v}/h25/w{w}", s.REF, "base")["d"] for w in ("0.25", "0.5", "0.75", "1")} for v in ("exact", "jitter10", "swap50")}},
          open(os.path.join(out, "exploratory_replay.json"), "w"), indent=1)
print("written")
