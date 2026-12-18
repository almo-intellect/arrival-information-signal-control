"""Second development grid: plans with several changes of light, longer horizons, the time lost by stopping. Seeds 101 to 103 only."""
import json, sys
variants = ["h25/w1/aydt2", "h25/w1/aydt2s", "h40/w1/aydt3", "h40/w1/aydt3s", "h60/w1/aydt4", "h60/w1/aydt4s", "h60/w0.5/aydt4s"]
kinds = ["none", "projection", "compact", "replay-exact", "positions"]
arms = [f"{k}/{v}" for k in kinds for v in variants if not (k == "none" and "/w0.5/" in v)] + ["none/h20/w1/-"]
jobs = [(a, s, d, k) for a in arms for s in ("base", "long", "slow") for d in ("moderate", "heavy") for k in (101, 102, 103)]
json.dump(jobs, open(sys.argv[1], "w")); print(len(arms), "arms,", len(jobs), "runs")
