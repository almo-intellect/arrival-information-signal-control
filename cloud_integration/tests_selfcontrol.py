"""Self-control (c_selfcontrol.py) against hand cases. Pure Python and numpy, no SUMO:  python tests_selfcontrol.py
Every check prints nothing when it holds and stops with an AssertionError otherwise; the last line reads "ALL ... PASSED"."""
import math
import time

import numpy as np

import c_selfcontrol as sc

G = {"EW": ["e", "w"], "NS": ["n", "s"]}
SAT = {a: 1.0 for a in "ewns"}
CFG = sc.SelfControlConfig(T=90, T_max=135, min_green=10, max_green=70, yellow=3, startup=1.5, clear=0.5, horizon=60)   # setup 4.5 s, lost 4 s
Z = np.zeros(60)


def arr(**kw):
    return {a: np.asarray(kw.get(a, Z), float) for a in "ewns"}


def q(**kw):
    return {a: float(kw.get(a, 0.0)) for a in "ewns"}


def near(x, y, tol=1e-9):
    return abs(x - y) <= tol * max(1.0, abs(y))


n = 0
# ---- Eq. 6: clearing time, largest solution
ct = lambda queue, x, rate, setup: sc.clearing_time(sc.cumulative(queue, x, 60), rate, setup)
assert near(ct(10, Z, 1.0, 0.0), 10.0); assert near(ct(10, Z, 1.0, 4.5), 10.0); n += 2
assert near(ct(10, np.full(60, 0.5), 1.0, 0.0), 20.0); n += 1            # g = 10 + 0.5 g
assert near(ct(10, np.full(60, 0.5), 1.0, 4.0), 24.0); n += 1            # g = 10 + 0.5 (4 + g)
assert near(ct(100, Z, 1.0, 0.0), 100.0); n += 1                         # cleared after the horizon
assert near(ct(50, np.ones(60), 1.5, 0.0), 60 + 20 / 1.5); n += 1        # 20 vehicles left at the horizon, served at 1.5/s
platoon = np.zeros(60); platoon[5:10] = 1.0
assert near(ct(5, platoon, 1.0, 0.0), 10.0); n += 1                      # platoon at the saturation rate right behind the queue: included
platoon[5:10] = 0.9
assert near(ct(5, platoon, 1.0, 0.0), 5.0); n += 1                       # slightly dispersed: the queue alone (knife edge of Eq. 6)
assert ct(0, Z, 1.0, 0.0) == 0.0 and ct(0, np.full(60, 0.3), 1.0, 0.0) == 0.0; n += 1   # nobody delayed: nothing anticipated
late = np.zeros(60); late[8:14] = 1.0
assert ct(0, late, 1.0, 4.5) == 0.0; n += 1                              # platoon 8 s away, setup 4.5 s: not yet anticipated
early = np.zeros(60); early[3:9] = 1.0
assert near(ct(0, early, 1.0, 4.5), 6.0); n += 1                         # platoon 3 s away: f(g) = 1.5 while it arrives at the saturation rate, then 6 - g

# ---- Eq. 9 and 15: with no arrivals, dw / n = tau0 - tau (the source's statement)
cum = sc.cumulative(10, Z, 60)
dw = sc.setup_waiting(cum, 1.0, 0.0, 4.5, 0.5)
assert near(dw, 45.0) and near(dw / 10.0, 4.5); n += 1
dw = sc.setup_waiting(sc.cumulative(10, np.full(60, 0.5), 60), 1.0, 0.0, 4.5, 0.1)   # g(tau') = 20 + tau': integral 4.5*20 + 4.5^2/2
assert near(dw, 4.5 * 20 + 4.5 ** 2 / 2, 1e-6); n += 1

# ---- Eq. 25, 26
rates = {"e": 0.5, "w": 0.5, "n": 0.2, "s": 0.2}
gm = sc.max_greens(G, rates, SAT, CFG)                                    # T_res = 90 (1 - 0.7) - 2 * 4 = 19
assert near(gm["EW"], 45 + 0.5 * 19) and near(gm["NS"], 18 + 0.5 * 19); n += 1
gm = sc.max_greens(G, {"e": 0.7, "w": 0.1, "n": 0.6, "s": 0.0}, SAT, CFG)   # over capacity: clipped to [10, 70]
assert 10 <= gm["NS"] <= 70 and 10 <= gm["EW"] <= 70; n += 1
# ---- Eq. 20
assert near(sc.critical(90, 0.1, CFG), 9.0) and near(sc.critical(135, 0.1, CFG), 0.0) and sc.critical(150, 0.1, CFG) < 0; n += 1

# ---- decisions
low = {a: 0.05 for a in "ewns"}
OPT = sc.SelfControlConfig(**{**CFG.__dict__, "stabilize": False})   # the optimisation rule alone
S = lambda: sc.State()
act = lambda *a, **k: sc.choose(*a, **k)[0]
assert act(S(), "EW", 20, q(e=10), arr(), SAT, G, OPT, low) == "EXTEND"; n += 1        # pi_EW = 1 > pi_NS = 0
assert act(S(), "EW", 20, q(e=10, n=5), arr(), SAT, G, OPT, low) == "EXTEND"; n += 1   # 1 > 5 / (4.5 + 5)
assert act(S(), "EW", 20, q(e=10, n=5), arr(), SAT, G, CFG, low) == "EXTEND"; n += 1   # the same with stabilisation (n_crit = 9 x 102.5 / 45 > 5)
assert act(S(), "EW", 20, q(n=3), arr(), SAT, G, OPT, low) == "SWITCH"; n += 1         # queue on green cleared, 3 waiting on red
assert act(S(), "EW", 5, q(n=30), arr(), SAT, G, CFG, low) == "EXTEND"; n += 1         # minimum green
assert act(S(), "EW", 70, q(e=30), arr(), SAT, G, CFG, low) == "FORCE_SWITCH"; n += 1  # maximum green of P1
assert act(S(), "EW", 20, q(), arr(), SAT, G, CFG, low) == "EXTEND"; n += 1            # nobody anywhere: rest in green
# a platoon approaching the red phase: anticipated only once it is within the setup time (green wave)
assert act(S(), "EW", 20, q(), arr(n=late), SAT, G, OPT, low) == "EXTEND"; n += 1
assert act(S(), "EW", 20, q(), arr(n=early), SAT, G, OPT, low) == "SWITCH"; n += 1
# unequal discharge: a red phase with two loaded approaches outranks one approach clearing on green
a, _, _, d = sc.choose(S(), "EW", 20, q(e=10, n=20, s=20), arr(), SAT, G, OPT, low)
assert a == "SWITCH" and near(d["tau_pen"], 4.5) and near(d["pi"]["NS"], 40 / 29); n += 1   # 40 / (4.5 + 4.5 + 20) > 1

# stabilisation: Q_NS = 0.1/s; at 40 s of green n_crit = 9 (135 - 59.5) / 45 = 15.1 > 12, at 60 s 11.1 < 12
r = {"e": 0.05, "w": 0.05, "n": 0.1, "s": 0.0}
st = S(); a, _, _, d = sc.choose(st, "EW", 40, q(e=30, n=12), arr(), SAT, G, CFG, r)
assert a == "EXTEND" and st.omega == [] and near(d["n_crit"], 9 * 75.5 / 45); n += 1
st = S(); a, _, _, d = sc.choose(st, "EW", 60, q(e=30, n=12), arr(), SAT, G, CFG, r)
assert a == "SWITCH" and st.omega == ["NS"] and "pi" not in d; n += 1                 # switched by the stabilisation rule
assert act(S(), "EW", 60, q(e=30, n=12), arr(), SAT, G, sc.SelfControlConfig(**{**CFG.__dict__, "stabilize": False}), r) == "EXTEND"; n += 1  # optimisation alone keeps
# (S2) once z >= T_max any waiting vehicle is served: T = 40, T_max = 60
c2 = sc.SelfControlConfig(**{**CFG.__dict__, "T": 40.0, "T_max": 60.0})
assert act(S(), "EW", 45, q(e=30, n=1), arr(), SAT, G, c2, r) == "EXTEND"; n += 1      # z = 3 + 45 + 4.5 + 1 = 53.5: n_crit = 4 x 6.5 / 20 = 1.3 > 1
assert act(S(), "EW", 55, q(e=30, n=1), arr(), SAT, G, c2, r) == "SWITCH"; n += 1      # z = 63.5: n_crit < 0
# leaving Omega: queue cleared, or green reached g_max
st = S(); st.omega = ["EW"]
assert act(st, "EW", 30, q(e=30), arr(), SAT, G, CFG, rates) == "EXTEND" and st.omega == ["EW"]; n += 1   # g_max(EW) = 54.5
assert act(st, "EW", 55, q(e=30), arr(), SAT, G, CFG, rates) == "EXTEND" and st.omega == []; n += 1      # removed; optimisation keeps (n = 0 on NS)
st = S(); st.omega = ["EW", "NS"]
assert act(st, "EW", 30, q(n=2), arr(), SAT, G, CFG, rates) == "SWITCH" and st.omega == ["NS"]; n += 1     # EW cleared: NS first
st = S(); st.omega = ["EW"]
assert act(st, "EW", 30, q(e=0.4, n=2), arr(), SAT, G, CFG, rates) == "EXTEND" and st.omega == []; n += 1   # 0.4 standing counts as cleared; the optimisation then serves the 0.4 (pi = 1)

# planned changes shared with neighbours
a, _, _, d = sc.choose(S(), "EW", 20, q(e=10, n=5), arr(), SAT, G, CFG, low)
assert sc.planned_changes(a, "EW", 20, d, CFG) == [10.0, 23.0]; n += 1                   # e clears in 10 s; NS gets at least 10 s after 3 s yellow
a, _, _, d = sc.choose(S(), "EW", 20, q(n=3), arr(), SAT, G, CFG, low)
assert sc.planned_changes(a, "EW", 20, d, CFG) == [0.0, 13.0]; n += 1

# ---- Eq. 13 against the priorities, one approach per phase, random situations (penalty not capped, no stabilisation)
G1 = {"A": ["e"], "B": ["n"]}
cfg = sc.SelfControlConfig(**{**CFG.__dict__, "stabilize": False, "cap_penalty": False, "step": 0.05})
rng, agree, tried = np.random.default_rng(3), 0, 0
for _ in range(500):
    sat = {"e": float(rng.choice([0.5, 1.0, 1.5])), "n": float(rng.choice([0.5, 1.0, 1.5]))}
    qq = {"e": float(rng.integers(1, 15)), "n": float(rng.integers(0, 15))}
    xx = {"e": rng.random(60) * rng.choice([0.0, 0.2, 0.4]), "n": rng.random(60) * rng.choice([0.0, 0.2, 0.4])}
    spent = float(rng.integers(10, 60))
    a, _, _, d = sc.choose(sc.State(), "A", spent, qq, xx, sat, G1, cfg, {"e": 0.1, "n": 0.1})
    tau1, g1, n1, tau2, g2, n2 = d["tau"]["A"], d["g"]["A"], d["n"]["A"], d["tau"]["B"], d["g"]["B"], d["n"]["B"]
    dw = sc.setup_waiting(sc.cumulative(qq["e"], xx["e"], 60), sat["e"], tau1, cfg.setup, cfg.step)
    keep = (tau1 + g1) * n2 <= dw + (tau2 + g2) * n1                     # Eq. 13 (ties keep, as the code does)
    tried += 1; agree += keep == (a == "EXTEND")
assert agree == tried, (agree, tried); n += 1

# ---- options
assert sc.split_options("aydX90") == ("ayd", {"T": 90.0, "T_max": 135.0}); n += 1
assert sc.split_options("aydX60M120p") == ("aydp", {"T": 60.0, "T_max": 120.0}); n += 1
assert sc.split_options("aydt2") == ("aydt2", {}); n += 1
for bad in ("aydM100", "aydX90M80"):
    try:
        sc.split_options(bad); raise AssertionError(bad)
    except ValueError:
        n += 1

# ---- time per decision (two phases, 60-s horizon, forecast on every approach)
t = time.perf_counter(); rng = np.random.default_rng(0)
for _ in range(500):
    sc.choose(sc.State(), "EW", float(rng.integers(10, 60)), {a: float(rng.integers(0, 12)) for a in "ewns"}, {a: rng.random(60) * 0.5 for a in "ewns"}, SAT, G, CFG, rates)
print(f"{1000 * (time.perf_counter() - t) / 500:.2f} ms per decision")
print(f"ALL {n} CHECKS PASSED")
