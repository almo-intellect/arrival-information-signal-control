"""Eighth development grid: schedule-driven control with queueing dynamics, arrivals grouped in 5-s steps. Seeds 101 to 103."""
import json, sys
arms = [f"{k}/{h}/{w}/aydQ" for k in ("none", "projection", "shared", "compact", "truth") for h in ("h25", "h40") for w in ("w1", "w0.7") if not (k in ("none", "truth") and w == "w0.7") and not (k == "none" and h == "h40")]
jobs = [(a, s, d, k) for a in arms for s in ("base", "long", "slow", "fast") for d in ("x40", "x70", "x90") for k in (101, 102, 103)]
json.dump(jobs, open(sys.argv[1], "w")); print(len(arms), "arms,", len(jobs), "runs")
