"""Seventh development grid: schedule-driven control with queueing dynamics. Seeds 101 to 103."""
import json, sys
arms = [f"{k}/{h}/{w}/aydQ{q}" for k, q in (("none", ""), ("projection", ""), ("dispersed", ""), ("shared", ""), ("shared", "q"), ("compact", ""), ("truth", "")) for h in ("h25", "h40", "h60") for w in ("w1", "w0.7") if not (k in ("none", "truth") and w == "w0.7")]
jobs = [(a, s, d, k) for a in arms for s in ("base", "long", "slow", "fast") for d in ("x40", "x70", "x90") for k in (101, 102, 103)]
json.dump(jobs, open(sys.argv[1], "w")); print(len(arms), "arms,", len(jobs), "runs")
