"""First development grid: which correction changes what. Seeds 101 to 103 only (development)."""
import json, sys
variants = ["h25/w0.5/-", "h25/w1/-", "h25/w0.5/a", "h25/w1/a", "h25/w1/ay", "h25/w1/ayd", "h25/w1/aydt", "h40/w1/aydt", "h60/w1/aydt", "h60/w0.5/aydt"]
kinds = ["none", "projection", "compact", "replay-exact", "positions"]
arms = [f"{k}/{v}" for k in kinds for v in variants if not (k == "none" and "/w0.5/" in v and v != "h25/w0.5/-")] + ["none/h20/w1/-", "none/h20/w1/aydt", "pressure"]
jobs = [(a, s, d, k) for a in arms for s in ("base", "long", "slow") for d in ("moderate", "heavy") for k in (101, 102, 103)]
json.dump(jobs, open(sys.argv[1], "w")); print(len(arms), "arms,", len(jobs), "runs")
