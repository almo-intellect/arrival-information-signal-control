"""Tuning of the foundation model for campaign B: the same nine settings as every other forecast, with a full hour of earlier traffic (scenarios w55, w85),
four streets, development seeds 101 to 103; and the references on the same hours."""
import json, sys
H = (("h25", "aydt2"), ("h40", "aydt3"), ("h60", "aydt4"))
jobs = [(a, s, d, k) for k in (101, 102, 103) for s in ("base", "long", "slow", "fast") for d in ("w55", "w85") for a in ["none/h40/w1/aydt3"] + [f"timestral-123M/{h}/w{w}/{o}" for h, o in H for w in ("0.5", "0.7", "1")]]
json.dump(jobs, open(sys.argv[1], "w")); print(len(jobs), "runs")
