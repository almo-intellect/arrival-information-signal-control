"""Fifth development grid: end cost with continuing arrivals (c), corrected count of the queue behind the zone (q). Seeds 101 to 103."""
import json, sys
arms = [f"{k}/{h}/{w}/{o}" for k, q in (("projection", "q"), ("shared", "q"), ("compact", ""), ("truth", ""), ("none", "")) for h, l in (("h40", "3"), ("h60", "4")) for w in (("w1", "w0.7") if k not in ("truth", "none") else ("w1",)) for o in (f"aydt{l}c{q}",)]
arms += ["projection/h40/w1/aydt3q", "shared/h40/w1/aydt3q", "projection/h60/w0.7/aydt4q", "shared/h60/w0.7/aydt4q", "recent/h40/w1/aydt3c"]
jobs = [(a, s, d, k) for a in arms for s in ("base", "long", "slow", "fast") for d in ("x40", "x70", "x90") for k in (101, 102, 103)]
json.dump(jobs, open(sys.argv[1], "w")); print(len(arms), "arms,", len(jobs), "runs")
