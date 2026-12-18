"""SchIC against brute force: the greedy recursion's schedule must never be better than the best of all orders, and equal or close to it; simple cases by hand."""
import itertools, time
import numpy as np
import schedule_driven as sd

def cost(order, c, spent, gmin, yellow, startup, back):
    """the source's transition, written independently"""
    x, s, pd, t, d = [0, 0], 0, spent, 0.0, 0.0
    for i in order:
        n, arr, dep = c[i][x[i]]; x[i] += 1
        if i != s:
            t = t + max(gmin - pd, 0); pst = t + yellow; ast = max(arr, pst)
            if pst > arr: ast += startup
            fin = ast + dep - arr; pd = fin - pst
        else:
            pst = t; ast = max(arr, pst); fin = ast + dep - arr; pd = fin - pst if arr - pst > back else pd + fin - pst
        d += n * (ast - arr); t = fin; s = i
    return d
rng = np.random.default_rng(0); gap = []
for k in range(300):
    n = rng.integers(1, 6, 2); c = []
    for i in range(2):
        a = np.sort(rng.uniform(0, 40, n[i])); a[0] = 0 if rng.random() < .5 else a[0]
        c.append(np.array([[rng.uniform(.2, 8), x, x + rng.uniform(.5, 4)] for x in a]))
        for j in range(1, n[i]): c[i][j, 1] = max(c[i][j, 1], c[i][j - 1, 2]); c[i][j, 2] = max(c[i][j, 2], c[i][j, 1] + .5)
    spent = float(rng.integers(0, 40)); first, ch, dl = np.zeros(2), np.zeros(16), np.zeros(1)
    job = sd.library().schic(n[0], *[np.ascontiguousarray(c[0][:, j % 3]) for j in range(4)], n[1], *[np.ascontiguousarray(c[1][:, j % 3]) for j in range(4)], 0, spent, 10., 3., 1.4, 16., 0, first, ch, 16, dl)
    best = min(cost(o, c, spent, 10., 3., 1.4, 16.) for o in set(itertools.permutations([0] * n[0] + [1] * n[1])))
    assert dl[0] >= best - 1e-6, (dl[0], best); gap.append(dl[0] - best)
print(f"300 random cases against all orders: equal in {np.mean(np.array(gap) < 1e-6):.0%}, mean excess {np.mean(gap):.3f} vehicle-s (kept one row per state, as in the source)")
g = {"EW": ["e", "w"], "NS": ["n", "s"]}; sat = {a: 1.0 for a in "nsew"}; z = {a: np.zeros(60) for a in "nsew"}
S = lambda green, spent, q, arr=z: sd.schedule(green, spent, {a: q.get(a, 0.) for a in "nsew"}, arr, sat, g, 10, 50, 3, 1.5)
assert S("EW", 20, {})[0] == -1; assert S("EW", 20, {"n": 5})[0] == 1; assert S("EW", 20, {"e": 5})[0] == 0
assert S("EW", 20, {"e": 8, "w": 8, "n": 1})[0] == 0  # a long queue on green is served before one vehicle on red
r = S("EW", 20, {"e": 4, "n": 4}); assert abs(r[3][0] - 4) < 1e-6  # change once the four vehicles have left (1 vehicle/s)
q = sd.clusters([4., 0.], np.vstack([np.full(20, .5), np.zeros(20)]), [1., 1.]); assert abs(q[0][2] - 8) < 1e-6 and abs(q[0][0] - 8) < 1e-6  # the queue of 4 meets 0.5/s: clears after 8 s
t = time.perf_counter()
for k in range(200): S("EW", 15, {a: float(rng.integers(0, 12)) for a in "nsew"}, {a: rng.random(60) * .5 for a in "nsew"})
print(f"hand cases passed; {1000 * (time.perf_counter() - t) / 200:.2f} ms per decision (60 s horizon)")

arr = {a: np.full(60, .3) if a in "ew" else np.zeros(60) for a in "nsew"}; q = {"n": 6., "s": 6., "e": 0., "w": 0.}
old = sd.schedule("NS", 20, q, arr, sat, g, 10, 50, 3, 1.5, dynamics=False); new = sd.schedule("NS", 20, q, arr, sat, g, 10, 50, 3, 1.5, dynamics=True)
assert new[4] < old[4] - 1, (old[4], new[4])  # vehicles that had to wait leave at the discharge rate: less delay than under the 2012 rule
print(f"2012 rule: {old[4]:.0f} vehicle-s, with queueing dynamics: {new[4]:.0f}")

one = sd.schedule("NS", 20, {"n": 2., "s": 0., "e": 10., "w": 0.}, {a: np.zeros(60) for a in "nsew"}, sat, g, 10, 50, 3, 1.5)  # ten vehicles on one approach need 10 s, not 5
assert abs(one[4] - 10 * (2 + 3 + 1.5)) < 1e-6, one  # they wait for the 2 s of the running phase, the yellow and the start-up loss
