"""Tuning for campaign B: the same nine settings (horizon 25, 40, 60 s; weight 0.5, 0.7, 1) for every forecast, development seeds 101 to 103,
four streets, five demand levels. One setting per forecast is then used for all streets and demands (lowest mean of delay / delay of the reference)."""
import json, sys
H = (("h25", "aydt2"), ("h40", "aydt3"), ("h60", "aydt4"))
arms = [f"{k}/{h}/w{w}/{o}" for k in ("recent", "projection", "dispersed", "shared", "ridge", "compact") for h, o in H for w in ("0.5", "0.7", "1")] + [f"{k}/{h}/w1/{o}" for k in ("none", "truth") for h, o in H] + ["none/h20/w1/-"]
jobs = [(a, s, d, k) for a in arms for s in ("base", "long", "slow", "fast") for d in ("x40", "x55", "x70", "x85", "x100") for k in (101, 102, 103)]
json.dump(jobs, open(sys.argv[1], "w")); print(len(arms), "arms,", len(jobs), "runs")
