"""Fourth development grid: queues behind the detector zone, cost of a stop. Seeds 101 to 103."""
import json, sys
arms = [f"{k}/{h}/{w}/{o}q" for k in ("projection", "dispersed", "shared") for h, o in (("h40", "aydt3"), ("h60", "aydt4")) for w in ("w1", "w0.7")]
arms += [f"{k}/h40/{w}/aydt3{s}" for k in ("truth", "compact") for s in ("u", "v") for w in ("w1", "w0.7")] + [f"shared/h40/{w}/aydt3q{s}" for s in ("u", "v") for w in ("w1", "w0.7")] + ["none/h40/w1/aydt3u", "none/h40/w1/aydt3v", "compact/h40/w1/aydt3q"]
jobs = [(a, s, d, k) for a in arms for s in ("base", "long", "slow", "fast") for d in ("x40", "x70", "x90") for k in (101, 102, 103)]
json.dump(jobs, open(sys.argv[1], "w")); print(len(arms), "arms,", len(jobs), "runs")
