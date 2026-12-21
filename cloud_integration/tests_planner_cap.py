"""
Tests of P2, the capacity-aware planner (planners_cap.py, planner_cap.c).   python tests_planner_cap.py

Part 1, pure Python (runs anywhere): option grammar, switching costs, the storage cap of the shared plans, the capped end cost against a
numerical integration, and hand cases of the new terms on a Python port of plan_multi_cap (port() below, written from planner_cap.c).
Part 2, needs gcc (the rented machine): skipped with a message where gcc is missing.
  2a  identity: with every new term off, planners_cap.best_switch takes the same decision as planners.best_switch (planner.c) in random
      situations, for the one-change planner (plan) and the several-change planner (plan_multi), with stop costs and option c.
      Expected: "identical decisions: N of N" and "largest cost difference: 0" for both.
  2b  the C end costs against the Python formulas (expected difference below 1e-9 relative).
  2c  plan_multi_cap with the terms on against the Python port (expected: the same decision in every case, or a cost tie below 1e-6).
  2d  time per decision with the terms on.
The script ends with "ALL ... PASSED" or stops at the first failed check.
"""
import math
import os
import shutil
import sys
import time
import types

import numpy as np

try:
    import traci  # noqa: F401  (imported by traffic_features; not used here)
except ImportError:          # a workstation without SUMO: the modules only need the name
    sys.modules["traci"] = types.ModuleType("traci")

import planners as pl
import planners_cap as pc

checks = 0


def check(condition, message=""):
    global checks
    assert condition, message
    checks += 1


# ================================================================ Python port of planner_cap.c (reference for 2c and the hand cases)

def _part(frm, to, s):
    a = frm if frm > s else s; b = to if to < s + 1 else s + 1
    return b - a if b > a else 0.0


def _finish(nc, n, q, sat, last, ready, hold, lost):
    cost, (a0, a1) = 0.0, ((nc, n) if last else (0, nc))
    until, left = hold, 0.0
    for i in range(a0, a1):
        cost += q[i] * ready + q[i] * q[i] / (2.0 * sat[i])
        t = ready + q[i] / sat[i]
        if q[i] > 0 and t > until:
            until = t
    for i in range(n):
        if i < a0 or i >= a1:
            left += q[i]
    if left > 0:
        for i in range(n):
            if i < a0 or i >= a1:
                cost += q[i] * (until + lost) + q[i] * q[i] / (2.0 * sat[i])
    return cost


def _finish_flow(nc, n, q, sat, rate, last, ready, hold, lost):
    cost, until, (a0, a1) = 0.0, hold, ((nc, n) if last else (0, nc))
    for i in range(a0, a1):
        net, Q = sat[i] - rate[i], q[i] + rate[i] * ready
        if net < 0.1 * sat[i]:
            net = 0.1 * sat[i]
        cost += q[i] * ready + 0.5 * rate[i] * ready * ready + Q * Q / (2.0 * net)
        if q[i] > 0 and ready + Q / net > until:
            until = ready + Q / net
    w = until + lost
    for i in range(n):
        if i < a0 or i >= a1:
            net, Q = sat[i] - rate[i], q[i] + rate[i] * w
            if net < 0.1 * sat[i]:
                net = 0.1 * sat[i]
            cost += q[i] * w + 0.5 * rate[i] * w * w + Q * Q / (2.0 * net)
    return cost


def area(q, r, W, s, a):
    """(integral of the queue, time it empties): arrivals r during [0, W), service s from a"""
    s = s if s > 0 else 1e-9
    if W <= a:
        Q = q + r * W
        return q * W + 0.5 * r * W * W + Q * (a - W) + Q * Q / (2.0 * s), (a + Q / s if Q > 0 else 0.0)
    Q, A = q + r * a, q * a + 0.5 * r * a * a
    if r >= s:
        QW = Q + (r - s) * (W - a)
        return A + 0.5 * (Q + QW) * (W - a) + QW * QW / (2.0 * s), (W + QW / s if QW > 0 else 0.0)
    empty = Q / (s - r)
    if a + empty <= W:
        return A + Q * Q / (2.0 * (s - r)), (a + empty if Q > 0 else 0.0)
    QW = Q - (s - r) * (W - a)
    return A + 0.5 * (Q + QW) * (W - a) + QW * QW / (2.0 * s), (W + QW / s if QW > 0 else 0.0)


def _finish_capped(nc, n, q, sat, rate, W, last, ready, hold, lost):
    cost, until, (a0, a1) = 0.0, hold, ((nc, n) if last else (0, nc))
    for i in range(a0, a1):
        c, t = area(q[i], rate[i], W, sat[i], ready); cost += c
        if t > until:
            until = t
    w = until + lost
    for i in range(n):
        if i < a0 or i >= a1:
            cost += area(q[i], rate[i], W, sat[i], w)[0]
    return cost


class _M:
    pass


def _advance(m, q, s, group, frm, closing, closed_at):
    cost = 0.0
    for i in range(m.n):
        g = 1 if i >= m.nc else 0
        f = _part(frm, 1e9, s) if g == group else (_part(closed_at, closed_at + m.clear, s) if g == closing else 0.0)
        a, cap, before = m.arr[i][s], m.sat[i] * f, q[i]
        q[i] += a
        out = q[i] if q[i] < cap else cap
        q[i] -= out
        cost += q[i]
        if a > 0 and (before > 0.05 or cap <= 0.0):
            cost += m.stop[i] * a
    return cost


def _end(m, q, group, ready, hold, lost):
    if m.window > 0:
        c = _finish_capped(m.nc, m.n, q, m.sat, m.crate, m.window, group, ready, hold, lost)
    elif m.rate is not None:
        c = _finish_flow(m.nc, m.n, q, m.sat, m.rate, group, ready, hold, lost)
    else:
        c = _finish(m.nc, m.n, q, m.sat, group, ready, hold, lost)
    if m.sw[group] > 0 and sum(q[i] for i in range(m.n) if (1 if i >= m.nc else 0) != group) > 0:
        c += m.sw[group]
    return c


def _search(m, level, t, group, frm, gstart, closed_at, q0, cost, k1):
    q = list(q0)
    for s in range(t, m.H + 1):
        if cost >= m.best:
            return
        if s == m.H:
            ready, hold = (frm - s if frm > s else 0.0), (gstart + m.gmin - s if gstart + m.gmin > s else 0.0)
            c = cost + _end(m, q, group, ready, hold, m.y + m.startup - m.clear)
            if c < m.best:
                m.best, m.bestk, m.plan = c, k1, list(m.path[:level])
            return
        if level < m.levels and s >= gstart + m.gmin and (s - gstart - m.gmin) % m.step == 0:
            m.path[level] = s
            cc = cost + m.sw[group] if m.sw[group] > 0 else cost
            _search(m, level + 1, s, 1 - group, s + m.y + m.startup, s + m.y, s, q, cc, k1)
        if s >= gstart + m.gmax:
            return
        cost += _advance(m, q, s, group, frm, 1 - group, closed_at)


def port(H, nc, q0, arr, sat, stop, rate, spent, startup, clear, yellow, gmin, gmax, levels, step, sw=(0.0, 0.0), crate=None, window=0.0):
    """Python port of plan_multi_cap: (k1, cost, planned changes)"""
    m = _M()
    m.H, m.nc, m.n, m.y, m.gmin, m.gmax, m.levels, m.step = H, nc, len(q0), yellow, gmin, gmax, levels, step
    m.arr, m.sat, m.stop, m.rate, m.startup, m.clear = arr, sat, stop, rate, startup, clear
    m.best, m.bestk, m.plan, m.path, m.sw, m.crate, m.window = 1e300, H, [], [0] * 16, [max(sw[0], 0.0), max(sw[1], 0.0)], crate, max(window, 0.0)
    q, cost = list(q0), 0.0
    frm = startup - spent
    earliest, latest = (gmin - spent if gmin > spent else 0), (gmax - spent if gmax > spent else 0)
    for s in range(H + 1):
        if s == H:
            c = cost + _end(m, q, 0, 0.0, 0.0, yellow + startup - clear)
            if c <= m.best:
                m.best, m.bestk, m.plan = c, H, []
            break
        m.path[0] = s
        if s >= earliest:
            _search(m, 1, s, 1, s + yellow + startup, s + yellow, s, q, cost + m.sw[0] if m.sw[0] > 0 else cost, s)
        if s >= latest or cost >= m.best:
            break
        cost += _advance(m, q, s, 0, frm, -1, 0.0)
    return m.bestk, m.best, m.plan


# ================================================================ part 1: pure Python
# options
check(pc.split_options("aydt4") == ("aydt4", {}))
check(pc.split_options("aydt2K1E30") == ("aydt2", {"switch_weight": 1.0, "switch_load": True, "end_window": 30.0}))
check(pc.split_options("aydt4L2.5E60B") == ("aydt4", {"switch_weight": 2.5, "switch_load": False, "end_window": 60.0, "storage": 1.0}))
check(pc.split_options("aydt3B0.8p") == ("aydt3p", {"storage": 0.8}))
for bad in ("aydt2L", "aydt2E", "aydt2L1K1"):
    try:
        pc.split_options(bad); check(False, bad)
    except ValueError:
        check(True)
check(pc.split_all("aydX90") == ("ayd", None, {"T": 90.0, "T_max": 135.0}))
check(pc.split_all("aydt2K1") == ("aydt2", {"switch_weight": 1.0, "switch_load": True}, None))
check(pc.split_all("aydt2") == ("aydt2", None, None))
try:
    pc.split_all("aydX90L1"); check(False)
except ValueError:
    check(True)
# the first digit left is still the number of changes campaign_b.py reads
for o, levels in (("aydt2K1E30", 2), ("aydt4L2.5E60B", 4), ("aydt3B0.8", 3)):
    base, _ = pc.split_options(o)
    check(next((int(x) for x in base if x.isdigit()), 0) == levels)

# switching costs: weight x lost time x discharge of the group being served
cfg = pc.Capacity(horizon=25, startup=1.44, clear=0.75, tail=1, levels=2, switch_weight=2.0)
sat4 = np.array([1.026, 1.026, 0.513, 0.513])
sw = pc.switching_costs(cfg, sat4, 2, 3)
lost = 3 + 1.44 - 0.75
check(abs(sw[0] - 2 * lost * 2.052) < 1e-12 and abs(sw[1] - 2 * lost * 1.026) < 1e-12)
cfgK = pc.Capacity(horizon=25, startup=1.44, clear=0.75, tail=1, levels=2, switch_weight=1.0, switch_load=True)
check(abs(pc.switching_costs(cfgK, sat4, 2, 3, load=0.5)[0] - 1.0 * lost * 2.052) < 1e-12)          # Y / (1 - Y) = 1 at Y = 0.5
check(abs(pc.switching_costs(cfgK, sat4, 2, 3, load=0.95)[0] - 9.0 * lost * 2.052) < 1e-12)         # capped at 9
check(pc.load_factor(1.2) == 9.0 and abs(pc.load_factor(0.2) - 0.25) < 1e-12)
check(pc.switching_costs(pc.Capacity(), sat4, 2, 3) == (0.0, 0.0))
g = {"EW": ["e", "w"], "NS": ["n", "s"]}
check(abs(pc.flow_ratio_sum({"e": 0.5, "w": 0.3, "n": 0.2, "s": 0.1}, {a: 1.0 for a in "ewns"}, g) - 0.7) < 1e-12)

# storage cap of the shared plans
f = np.full(10, 1.0)
check(np.array_equal(pc.cap_entries(f, np.zeros(10), 1e9, 1.0), f))                                     # room enough: unchanged, bit for bit
e = pc.cap_entries(f, np.zeros(10), 3.0, 1.0)
check(np.allclose(e, [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]))                                                 # three fit, the rest wait
e = pc.cap_entries(f, np.r_[np.zeros(5), np.full(5, 2.0)], 3.0, 1.5)
check(np.allclose(e, [1, 1, 1, 0, 0, 1.5, 1.5, 1.5, 1.5, 1.0]))                                       # room returns as vehicles leave; backlog at 1.5/s
check(abs(e.sum() - 10.0) < 1e-9)                                                                     # all ten enter within the ten seconds
check(np.allclose(pc.cap_entries(f, np.zeros(10), -4.0, 1.0), 0.0))                                   # block over-full: nothing enters

# capped end cost against a numerical integration (Euler, dt = 1 ms)
def numeric(q, r, W, s, a, dt=1e-3):
    t, x, A, last = 0.0, q, 0.0, 0.0
    while True:
        x += (r if t < W else 0.0) * dt
        if t >= a:
            x -= min(x, s * dt)
        A += x * dt; t += dt
        if x > 1e-12:
            last = t
        if t > a and t > W and x <= 1e-12:
            return A, last


rng = np.random.default_rng(5)
for _ in range(40):
    q, r, s = float(rng.uniform(0, 12)), float(rng.choice([0.0, 0.3, 0.9, 1.0, 1.4])), 1.0
    W, a = float(rng.choice([0.0, 5.0, 20.0, 60.0])), float(rng.choice([0.0, 2.0, 8.0, 30.0]))
    A, T = area(q, r, W, s, a); An, Tn = numeric(q, r, W, s, a)
    check(abs(A - An) <= 0.02 * max(1.0, An) and abs(T - Tn) <= 0.02 * max(1.0, Tn), (q, r, W, s, a, A, An, T, Tn))
# window 0 = the end cost of option t; long window with r < s = option c (where c's floor does not bind)
for _ in range(200):
    q = list(rng.uniform(0, 10, 4)); sat = list(rng.choice([0.5, 1.0, 1.5], 4)); rate = [float(x) * 0.6 for x in rng.uniform(0, 1, 4) * np.array(sat)]
    last, ready, hold, lost = int(rng.integers(0, 2)), float(rng.uniform(0, 5)), float(rng.uniform(0, 10)), 3.7
    c0, ct = _finish_capped(2, 4, q, sat, [0.0] * 4, 0.0, last, ready, hold, lost), _finish(2, 4, q, sat, last, ready, hold, lost)
    check(abs(c0 - ct) <= 1e-9 * max(1.0, ct), (c0, ct))
    c0 = _finish_capped(2, 4, q, sat, rate, 0.0, last, ready, hold, lost)
    check(abs(c0 - ct) <= 1e-9 * max(1.0, ct))                                                         # W = 0: arrivals never counted
    cl, cf = _finish_capped(2, 4, q, sat, rate, 1e7, last, ready, hold, lost), _finish_flow(2, 4, q, sat, rate, last, ready, hold, lost)
    check(abs(cl - cf) <= 1e-6 * max(1.0, cf), (cl, cf))
# bounded at and above capacity, and growing with the window
for r in (1.0, 1.3):
    costs = [_finish_capped(2, 4, [5.0, 5.0, 5.0, 5.0], [1.0] * 4, [r] * 4, W, 0, 0.0, 0.0, 3.7) for W in (10, 30, 60, 120)]
    check(all(np.isfinite(costs)) and all(b > a for a, b in zip(costs, costs[1:])), costs)

# hand cases of the new terms on the port
H, nc = 25, 2
both = [list(np.full(H, 0.4)) for _ in range(4)]
base = dict(H=H, nc=nc, sat=[1.0] * 4, stop=[0.0] * 4, rate=None, spent=20, startup=1.5, clear=0.5, yellow=3, gmin=10, gmax=70, levels=3, step=2)
k0, _, p0 = port(q0=[2.0, 2.0, 6.0, 6.0], arr=both, **base)
k1, _, p1 = port(q0=[2.0, 2.0, 6.0, 6.0], arr=both, sw=(1e5, 1e5), **base)
check(k0 < H and len(p0) >= 2, (k0, p0))                    # without the cost: several changes in 25 s
check(len(p1) <= 1, (k1, p1))                               # with a huge cost: at most the one change the end would imply anyway
empty_cur = [list(np.zeros(H)), list(np.zeros(H)), list(np.full(H, 0.3)), list(np.full(H, 0.3))]
k2, _, _ = port(q0=[0.0, 0.0, 8.0, 8.0], arr=empty_cur, sw=(1e5, 1e5), **base)
k3, _, _ = port(q0=[0.0, 0.0, 8.0, 8.0], arr=empty_cur, **base)
check(k2 == k3 == 0, (k2, k3))                              # a change that must come anyway is not postponed by its cost
ks = [port(q0=[3.0, 3.0, 4.0, 4.0], arr=both, sw=(w * 3.5 * 2, w * 3.5 * 2), **base)[0] for w in (0, 1, 3, 10)]
check(ks[0] <= ks[-1], ks)                                  # a higher cost does not bring the first change forward here
print(f"part 1 (pure Python): {checks} checks passed; first change by switching weight 0/1/3/10: {ks}")

# ================================================================ part 2: needs gcc
if shutil.which("gcc") is None:
    print("part 2 SKIPPED: gcc not found (run this script on the rented machine)")
    print(f"ALL {checks} CHECKS OF PART 1 PASSED")
    sys.exit(0)

lib = pc.library()
groups_of = lambda n_ew, n_ns: {"EW": ["e", "w"][:n_ew], "NS": ["n", "s"][:n_ns]}

# 2a identity, one-change planner (plan): the settings of tests_planner.py and of the corrected planner
rng, same, worst, n = np.random.default_rng(0), 0, 0.0, 3000
for _ in range(n):
    H = int(rng.choice([20, 25, 30, 40])); tail = int(rng.integers(0, 2)); clear = float(rng.choice([0.0, 0.75])); startup = float(rng.choice([2.0, 1.44, 2.77]))
    kw = dict(horizon=H, saturation=1.0, min_green=10, max_green=float(rng.choice([50, 70, 90])), yellow=int(rng.choice([3, 5])), startup=startup, clear=clear, tail=tail)
    groups = groups_of(int(rng.integers(1, 3)), int(rng.integers(1, 3))); app = groups["EW"] + groups["NS"]
    q = {a: float(rng.integers(0, 12)) for a in app}; arr = {a: rng.random(H) * rng.choice([0, .1, .4]) for a in app}
    sat = {a: float(rng.choice([0.5, 1.0, 1.5])) for a in app}; green, spent = str(rng.choice(["NS", "EW"])), float(rng.integers(0, 91))
    a, ca = pl.best_switch(green, spent, q, arr, pl.Corrected(**kw), sat, groups)
    b, cb = pc.best_switch(green, spent, q, arr, pc.Capacity(**kw), sat, groups)
    same += a == b; worst = max(worst, abs(ca - cb))
print(f"2a plan:        identical decisions: {same} of {n}; largest cost difference: {worst}")
check(same == n and worst == 0.0)

# 2a identity, several changes (plan_multi), with stop costs and option c (continuing arrivals)
same, worst, n = 0, 0.0, 3000
for _ in range(n):
    H, L = [(25, 2), (40, 3), (60, 4), (25, 3), (40, 2)][int(rng.integers(0, 5))]
    speed = float(rng.choice([8.33, 13.89, 19.44]))
    kw = dict(horizon=H, min_green=10, max_green=float(rng.choice([50, 70, 90, 120])), yellow=int(rng.choice([3, 5])), startup=float(rng.choice([0.18, 1.44, 2.77])),
              clear=float(rng.choice([0.22, 0.75, 1.34])), tail=1, levels=L, step=int(rng.choice([1, 2, 3])),
              stop=float(rng.choice([0.0, 1.0, 2.0, pl.stop_loss(speed)])))
    groups = groups_of(int(rng.integers(1, 3)), int(rng.integers(1, 3))); app = groups["EW"] + groups["NS"]
    q = {a: float(rng.integers(0, 14)) + float(rng.choice([0.0, 10.0]) if rng.random() < 0.1 else 0.0) for a in app}
    arr = {a: rng.random(H) * rng.choice([0, .1, .4, .8]) for a in app}
    sat = {a: float(rng.choice([0.05, 0.406, 0.513, 1.026, 1.138])) for a in app}
    rates = {a: float(rng.uniform(0, 1.2) * sat[a]) for a in app} if rng.random() < 0.3 else None
    green, spent = str(rng.choice(["NS", "EW"])), float(rng.integers(0, 121))
    pa, pb = [], []
    a, ca = pl.best_switch(green, spent, q, arr, pl.Corrected(**kw), sat, groups, plan=pa, rates=rates)
    b, cb = pc.best_switch(green, spent, q, arr, pc.Capacity(**kw), sat, groups, plan=pb, rates=rates)
    same += a == b and pa == pb; worst = max(worst, abs(ca - cb))
print(f"2a plan_multi:  identical decisions and planned changes: {same} of {n}; largest cost difference: {worst}")
check(same == n and worst == 0.0)

# 2b the C end costs against the Python formulas
d = np.ascontiguousarray
for _ in range(500):
    q = d(rng.uniform(0, 12, 4)); sat = d(rng.choice([0.05, 0.5, 1.0, 1.5], 4)); rate = d(rng.uniform(0, 1.5, 4) * sat)
    W, last, ready, hold, lost = float(rng.choice([0.0, 10.0, 30.0, 60.0, 1e6])), int(rng.integers(0, 2)), float(rng.uniform(0, 6)), float(rng.uniform(0, 10)), float(rng.uniform(0, 6))
    c, p = lib.end_cost_capped(2, 4, q, sat, rate, W, last, ready, hold, lost), _finish_capped(2, 4, list(q), list(sat), list(rate), W, last, ready, hold, lost)
    check(abs(c - p) <= 1e-9 * max(1.0, abs(p)), (c, p))
    c, p = lib.end_cost_plain(2, 4, q, sat, last, ready, hold, lost), _finish(2, 4, list(q), list(sat), last, ready, hold, lost)
    check(abs(c - p) <= 1e-9 * max(1.0, abs(p)), (c, p))
    c, p = lib.end_cost_flow(2, 4, q, sat, rate, last, ready, hold, lost), _finish_flow(2, 4, list(q), list(sat), list(rate), last, ready, hold, lost)
    check(abs(c - p) <= 1e-9 * max(1.0, abs(p)), (c, p))
print("2b end costs: C and Python agree in 1,500 cases")

# 2c plan_multi_cap with the terms on against the port
same, ties, n = 0, 0, 300
for _ in range(n):
    H, L = [(20, 2), (25, 2), (25, 3)][int(rng.integers(0, 3))]
    app, nc = ["e", "w", "n", "s"], 2
    q0 = [float(rng.integers(0, 14)) for _ in app]; arr = [list(rng.random(H) * rng.choice([0, .1, .4, .8])) for _ in app]
    sat = list(rng.choice([0.05, 0.513, 1.026], 4)); stop = list(np.full(4, float(rng.choice([0.0, 2.0]))))
    rate = list(rng.uniform(0, 1.3, 4) * np.array(sat)); spent = int(rng.integers(0, 71)); y = int(rng.choice([3, 5]))
    sw = (float(rng.choice([0.0, 5.0, 30.0, 200.0])), float(rng.choice([0.0, 5.0, 30.0, 200.0]))); W = float(rng.choice([0.0, 20.0, 60.0]))
    flow = int(rng.random() < 0.3)
    args = dict(spent=spent, startup=1.44, clear=0.75, yellow=y, gmin=10, gmax=70, levels=L, step=2)
    kp, cp, planp = port(H, nc, q0, arr, sat, stop, rate if flow else None, sw=sw, crate=rate, window=W, **args)
    best, ch = np.zeros(1), np.zeros(16, dtype=np.int32)
    kc = lib.plan_multi_cap(H, nc, 4, d(q0, dtype=float), d(np.vstack(arr), dtype=float), d(sat, dtype=float), d(stop, dtype=float), d(rate, dtype=float), flow, spent, 1.44, 0.75, y,
                            10, 70, L, 2, sw[0], sw[1], d(rate, dtype=float), W, best, ch)
    planc = [int(x) for x in ch if x >= 0]
    if kc == kp and planc == planp:
        same += 1
    elif abs(best[0] - cp) <= 1e-6 * max(1.0, cp):
        ties += 1
print(f"2c terms on: C = Python port in {same} of {n} cases, cost ties (different plan, same cost within 1e-6) in {ties}")
check(same + ties == n)

# 2d time per decision with the terms on (horizon, changes as the P1 settings)
groups = {"EW": ["e", "w"], "NS": ["n", "s"]}; sat = {a: 1.026 for a in "ewns"}
for H, L in ((25, 2), (40, 3), (60, 4)):
    cfg = pc.Capacity(horizon=H, min_green=10, max_green=70, yellow=3, startup=1.44, clear=0.75, tail=1, levels=L, step=2, switch_weight=1.0, switch_load=True, end_window=30.0)
    t = time.perf_counter()
    for _ in range(100):
        q = {a: float(rng.integers(0, 12)) for a in "ewns"}; arr = {a: rng.random(H) * .5 for a in "ewns"}
        pc.best_switch("EW", 12.0, q, arr, cfg, sat, groups, 3, rates={a: 0.4 for a in "ewns"}, load=0.8)
    print(f"2d horizon {H}, {L} changes, terms on: {1000 * (time.perf_counter() - t) / 100:.2f} ms per decision")
print(f"ALL {checks} CHECKS PASSED")
