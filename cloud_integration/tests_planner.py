"""The C planner with the original settings must choose the same switch times as the original Python planner."""
import numpy as np
import lookahead as la, planners as pl
rng, same, n = np.random.default_rng(0), 0, 3000
groups = {"NS": ["n", "s"], "EW": ["e", "w"]}
for _ in range(n):
    H = int(rng.choice([20, 25, 30])); cfg = la.LookaheadConfig(horizon=H, saturation=1.0, min_green=10, max_green=50, yellow=3)
    cc = pl.Corrected(horizon=H, saturation=1.0, min_green=10, max_green=50, yellow=3)
    q = {a: float(rng.integers(0, 12)) for a in "nsew"}; arr = {a: rng.random(H) * rng.choice([0, .1, .4]) for a in "nsew"}
    sat = {a: float(rng.choice([0.5, 1.0, 1.5])) for a in "nsew"}; green, spent = str(rng.choice(["NS", "EW"])), float(rng.integers(0, 51))
    a = la._best(green, spent, q, arr, cfg, sat, groups); b, _ = pl.best_switch(green, spent, q, arr, cc, sat, groups); same += a == b
    if a != b and n < 50: print(a, b, H, spent)
print(f"{same} of {n} decisions identical")
