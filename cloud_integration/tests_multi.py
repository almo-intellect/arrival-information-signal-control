"""plan_multi with at most two changes searched every second must find the same cost as plan() with tail = 1, and never a worse one with more."""
import numpy as np, time
import planners as pl
rng = np.random.default_rng(1); groups = {"NS": ["n", "s"], "EW": ["e", "w"]}; worst, better, times = 0.0, 0, []
for k in range(400):
    H = int(rng.choice([25, 40])); base = dict(horizon=H, min_green=10, max_green=50, yellow=3, startup=1.44, clear=0.75, tail=1)
    q = {a: float(rng.integers(0, 12)) for a in "nsew"}; arr = {a: rng.random(H) * rng.choice([0, .1, .4]) for a in "nsew"}; sat = {a: 1.026 for a in "nsew"}
    g, spent = str(rng.choice(["NS", "EW"])), float(rng.integers(10, 40))
    _, c2 = pl.best_switch(g, spent, q, arr, pl.Corrected(**base), sat, groups, 3)
    _, m2 = pl.best_switch(g, spent, q, arr, pl.Corrected(**base, levels=2, step=1), sat, groups, 3)
    _, m4 = pl.best_switch(g, spent, q, arr, pl.Corrected(**base, levels=4, step=1), sat, groups, 3)
    worst = max(worst, abs(c2 - m2)); better += m4 < m2 - 1e-6; assert m4 <= m2 + 1e-6
for H, L, st in ((25, 2, 2), (40, 3, 2), (60, 4, 2), (60, 4, 3)):
    t = time.perf_counter()
    for k in range(60):
        q = {a: float(rng.integers(0, 12)) for a in "nsew"}; arr = {a: rng.random(H) * .5 for a in "nsew"}
        pl.best_switch("EW", 12.0, q, arr, pl.Corrected(horizon=H, startup=1.44, clear=.75, tail=1, levels=L, step=st, stop=4.2), sat, groups, 3)
    print(f"horizon {H}, {L} changes, step {st}: {1000 * (time.perf_counter() - t) / 60:.2f} ms per decision")
print("largest cost difference with two changes:", round(worst, 9), "| more changes found a better plan in", better, "of 400")
