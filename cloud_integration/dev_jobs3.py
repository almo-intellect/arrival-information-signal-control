"""Third development grid: forecasts without training (projection, dispersion, shared plans) against the model, light to near-capacity traffic. Seeds 101 to 103."""
import json, sys
kinds = ["projection", "dispersed", "shared", "compact", "truth", "positions", "none"]
arms = [f"{k}/{v}" for k in kinds for v in (["h40/w1/aydt3", "h60/w1/aydt4"] + ([] if k in ("none", "truth", "positions") else ["h40/w0.7/aydt3", "h60/w0.7/aydt4"]))] + ["none/h20/w1/-", "projection/h25/w0.5/-", "compact/h25/w0.5/-"]
jobs = [(a, s, d, k) for a in arms for s in ("base", "long", "slow", "fast") for d in ("x40", "x70", "x90") for k in (101, 102, 103)]
json.dump(jobs, open(sys.argv[1], "w")); print(len(arms), "arms,", len(jobs), "runs")
