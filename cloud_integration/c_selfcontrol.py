"""
P3: self-control of traffic lights after Laemmer and Helbing (2008), for the two-phase signals of this study (Stage 1 of
PLAN_GOOD_PAPER.md, item 1c). Pure Python and numpy; no SUMO is needed to import or test it (tests_selfcontrol.py).

Source: S. Laemmer and D. Helbing, "Self-control of traffic lights and vehicle flows in urban road networks", J. Stat. Mech. (2008)
P04019, doi 10.1088/1742-5468/2008/04/P04019. Read: arXiv 0802.0403 v2, Sections 2-5. Equation numbers below are those of arXiv v2
(verified_refs.json cautions that they should be checked against the journal version). Taken from the source:

  Eq. 6, 7   anticipated green time g_i needed to clear the queue if service starts after the remaining setup tau_i:
             N_dep_i(t) + g_i Q_max_i = N_exp_i(t + tau_i + g_i), the largest solution; anticipated vehicles n_i = g_i Q_max_i.
             Here N_exp - N_dep at t + s = queue now + expected arrivals at the stop line up to s (the forecast enters here).
  Eq. 9      extra waiting from the setup needed to come back: dw_i = Q_max_i * integral from tau_i(t) to tau0_i of g_i(t, tau') dtau'.
  Eq. 15, 16 priority pi_i = n_i / (tau_pen_i + tau_i + g_i), with tau_pen_i = dw_sigma / n_sigma for i != sigma (sigma = the flow
             being served) and 0 for sigma; the source states that this ratio lies between 0 and tau0_sigma.
  Eq. 10     optimisation rule: serve the flow with the highest priority.
  Sec. 4.4   stabilisation rule: an ordered set Omega; a flow joins it when more than n_crit_i vehicles are to be served, and leaves it
             when its queue is cleared (n_i = 0) or its green has reached g_max_i; while Omega is not empty its first element is
             served, first come first served (Eq. 17).
  Eq. 18     anticipated service interval z_i = r_i + tau0_i + g_i (red time so far, setup, anticipated green).
  Eq. 20     n_crit_i(z_i) = Qbar_i T (T_max - z_i) / (T_max - T); T desired and T_max maximum service interval.
  Eq. 25, 26 g_max_i = (Qbar_i / Q_max_i) T + Q_max_i / sum(Q_max) T_res,  T_res = T (1 - sum Qbar_i / Q_max_i) - sum tau0_i.
  Values     T = 120 s, T_max = 180 s (isolated intersection, Sec. 5.1); T = 90 s, T_max = 150 s (network, Sec. 5.3); tau0 = 5 s.

Our adaptation (not in the source, which treats single conflicting flows in a fluid model without minimum green):
  - A "flow" is one of the two phases (groups). Its approaches are served side by side: g of the phase = the largest g of its
    approaches, n of the phase = the sum of the approaches' n (vehicles served in tau + g), Qbar = sum of the approaches' 5-min average
    arrival rates; in Eq. 25 the flow ratio of a phase is that of its fullest approach (Qbar_a / Q_max_a, largest) and Q_max of a phase
    is the sum of its approaches' discharge rates.
  - Q_max = the measured discharge rate (campaign B's option d). Setup tau0 = yellow + start-up loss (the time from a change until the new
    phase discharges); in T_res (Eq. 26) each change costs the lost time yellow + start-up loss - seconds of yellow still used.
    The phase on green has the remaining setup tau = max(start-up loss - elapsed green, 0).
  - Expected arrivals are known for the planning horizon only (the forecast, 60 s); after it none are assumed, so the largest solution
    of Eq. 6 is finite. Arrivals are spread evenly within each second, so N_exp is piecewise linear and Eq. 6 is solved exactly.
  - Hard limits of P1 on top of both rules: minimum green 10 s, maximum green 70 s (forced change), yellows from the network.
    g_max of Eq. 25 is clipped to [minimum green, maximum green].
  - tau_pen is capped at tau0 of the phase on green (the range the source states; with discrete arrivals the ratio can exceed it).
    With no vehicles anticipated for the phase on green (n = 0) its priority is 0.
  - A phase joins Omega only while it is red (Eq. 18 anticipates the interval before its service starts), when n > n_crit (strictly).
    "Queue cleared" = no vehicle standing in the phase's stop-line zones (with the spillback vehicles counted as the planner does).
  - Before the first 5-s bin Qbar = 0, so n_crit = 0 and any waiting vehicle joins Omega (the measures exclude the first 10 minutes).
  - Ties of priority keep the running phase; with nobody anywhere the light rests in its green.
  - Shared plans: the signal shares as its plan the anticipated end of the running green (tau + g, within the green limits) and the
    anticipated green of the other phase after it (see planned_changes).

Arm grammar (option letters not used by campaign_b.py):  X<T> self-control with desired service interval T (s);  M<T_max> maximum
service interval (default 1.5 T, as 180/120 in the source). Example: shared/h60/w0.7/aydX90/g70 (a: forecast at its age, y: the
street's yellow, d: measured discharge; the forecast weight w scales the forecast vehicles in N_exp as for the planner).
"""
import math
import re
from dataclasses import dataclass, field

import numpy as np

EMPTY = 1e-9          # vehicles: fewer count as none
CLEARED = 0.5         # vehicles standing in a phase's zones: fewer means its queue is cleared


@dataclass
class SelfControlConfig:
    T: float = 90.0               # s, desired service interval
    T_max: float = 135.0          # s, maximum service interval
    min_green: float = 10.0
    max_green: float = 70.0
    yellow: float = 3.0
    startup: float = 1.44         # s before a new green discharges (measured, 50 km/h)
    clear: float = 0.75           # s of yellow still used by the phase that ends
    horizon: int = 60             # s of expected arrivals (the planner's horizon of the arm)
    forecast_weight: float = 1.0  # applied where the arrivals are built (planners.arrivals_from_zone)
    step: float = 0.5             # s, grid for the integral of Eq. 9
    optimize: bool = True         # optimisation rule (Eq. 10, 16)
    stabilize: bool = True        # stabilisation rule (Sec. 4.4, Eq. 17-20, 25)
    cap_penalty: bool = True      # tau_pen at most tau0 of the phase on green

    @property
    def setup(self):
        return self.yellow + self.startup

    @property
    def lost(self):
        return max(self.yellow + self.startup - self.clear, 0.0)


@dataclass
class State:
    """What self-control remembers at one signal: the ordered set Omega and counts for the record"""
    omega: list = field(default_factory=list)
    counts: dict = field(default_factory=lambda: {"decisions": 0, "stabilising": 0, "joins": 0, "switch_opt": 0, "switch_stab": 0, "forced": 0})


SC_TERM = re.compile(r"([XM])(\d+(?:\.\d+)?)")


def split_options(options):
    """('aydX90M150', ...) -> ('ayd', {'T': 90.0, 'T_max': 150.0}); {} if X is absent. The letters and their numbers are removed so that
    campaign_b.py's own checks see only its options."""
    terms, rest, pos = {}, [], 0
    for m in SC_TERM.finditer(options):
        rest.append(options[pos:m.start()]); pos = m.end()
        terms["T" if m.group(1) == "X" else "T_max"] = float(m.group(2))
    rest.append(options[pos:])
    if terms and "T" not in terms:
        raise ValueError(f"M needs X (self-control): {options}")
    if terms:
        terms.setdefault("T_max", 1.5 * terms["T"])
        if terms["T_max"] <= terms["T"]:
            raise ValueError(f"T_max must exceed T: {options}")
    return "".join(rest), terms


# ---------------------------------------------------------------- Eq. 6, 7, 9

def cumulative(queue, arrivals, horizon=None):
    """N_exp - N_dep at s = 0, 1, ..., H seconds from now: the queue plus the expected arrivals at the stop line"""
    x = np.asarray(arrivals, float)
    if horizon is not None:
        x = x[:horizon]
    return float(queue) + np.concatenate(([0.0], np.cumsum(x)))


def clearing_time(cum, rate, setup):
    """Eq. 6: the largest g >= 0 with cum(setup + g) - rate * g >= 0, cum piecewise linear between whole seconds and constant after the
    horizon (no arrivals known beyond it). Returns inf if rate <= 0 and vehicles are expected."""
    H = len(cum) - 1
    if rate <= 0:
        return math.inf if cum[-1] > EMPTY else 0.0
    if setup >= H:
        return cum[H] / rate
    k0 = int(math.floor(setup))
    a_setup = cum[k0] + (setup - k0) * (cum[k0 + 1] - cum[k0])
    ks = np.arange(k0 + 1, H + 1, dtype=float)
    g = np.concatenate(([0.0], ks - setup))
    f = np.concatenate(([a_setup], cum[k0 + 1:] - rate * (ks - setup)))
    i = int(np.nonzero(f >= 0)[0][-1])           # f[0] = a_setup >= 0, so there is one
    if i == len(f) - 1:                           # still vehicles at the horizon: served after it at `rate`
        return float(g[i] + f[i] / rate)
    return float(g[i] + f[i] / (f[i] - f[i + 1]) * (g[i + 1] - g[i]))


def setup_waiting(cum, rate, tau, tau0, step=0.5):
    """Eq. 9: Q_max * integral from tau to tau0 of g(tau') dtau' (trapezoid rule, step at most `step` s)"""
    if tau0 <= tau:
        return 0.0
    m = max(2, int(math.ceil((tau0 - tau) / step)) + 1)
    taus = np.linspace(tau, tau0, m)
    g = np.array([clearing_time(cum, rate, t) for t in taus])
    if not np.all(np.isfinite(g)):
        return math.inf
    return float(rate * np.sum((g[1:] + g[:-1]) * np.diff(taus)) / 2.0)


def phase_estimate(members, queues, arrivals, saturations, setup, horizon):
    """Anticipated green g (largest of the approaches), anticipated vehicles n (sum) of one phase whose service starts after `setup` s"""
    g, n, cums = 0.0, 0.0, {}
    for a in members:
        cum = cumulative(queues[a], arrivals[a], horizon)
        ga = clearing_time(cum, saturations[a], setup)
        cums[a] = cum
        if ga > g:
            g = ga
        n += saturations[a] * ga if math.isfinite(ga) else math.inf
    return g, n, cums


def priority(n, tau, g, penalty=0.0):
    """Eq. 16; 0 when no vehicle is anticipated"""
    if n <= EMPTY:
        return 0.0
    if not math.isfinite(n):
        return 0.0 if not math.isfinite(g) else math.inf
    d = penalty + tau + g
    return n / d if d > 0 else math.inf


def max_greens(groups, rates, saturations, cfg):
    """Eq. 25, 26 per phase, clipped to [minimum green, maximum green]"""
    ratio = {p: max((rates[a] / saturations[a] if saturations[a] > 0 else 0.0) for a in m) for p, m in groups.items()}
    cap = {p: sum(saturations[a] for a in m) for p, m in groups.items()}
    total = sum(cap.values())
    residual = cfg.T * (1.0 - sum(ratio.values())) - len(groups) * cfg.lost
    return {p: min(max(ratio[p] * cfg.T + cap[p] / total * residual, cfg.min_green), cfg.max_green) for p in groups}


def critical(z, qbar, cfg):
    """Eq. 20"""
    return qbar * cfg.T * (cfg.T_max - z) / (cfg.T_max - cfg.T)


# ---------------------------------------------------------------- one decision

def choose(state, green, spent, queues, arrivals, saturations, groups, cfg, rates, capacities=None):
    """(action, reason, kind, details) for the signal with `green` on for `spent` s. queues/arrivals: per approach, as for the planner
    (arrivals per second at the stop line over the horizon, forecast included); saturations: discharge rates as the planner uses them
    (blocked exits reduced); rates: measured 5-min average arrival rates per approach (Qbar); capacities: discharge rates without the
    blocked-exit reduction, for Eq. 25 (default: saturations). Updates state.omega."""
    other = next(p for p in groups if p != green)
    capacities = capacities or saturations
    H = cfg.horizon
    tau_g, tau0 = max(cfg.startup - spent, 0.0), cfg.setup
    g_g, n_g, cums_g = phase_estimate(groups[green], queues, arrivals, saturations, tau_g, H)
    g_o, n_o, _ = phase_estimate(groups[other], queues, arrivals, saturations, tau0, H)
    d = {"g": {green: g_g, other: g_o}, "n": {green: n_g, other: n_o}, "tau": {green: tau_g, other: tau0}}
    state.counts["decisions"] += 1
    if cfg.stabilize:
        gmax = max_greens(groups, rates, capacities, cfg)
        d["g_max"] = gmax
        cleared = sum(queues[a] for a in groups[green]) < CLEARED
        if green in state.omega and (cleared or spent >= gmax[green]):
            state.omega.remove(green)
        z = (cfg.yellow + spent) + tau0 + g_o                     # Eq. 18: red so far + setup + anticipated green
        n_crit = critical(z, sum(rates[a] for a in groups[other]), cfg)
        d["z"], d["n_crit"] = z, n_crit
        if other not in state.omega and n_o > n_crit and n_o > EMPTY:
            state.omega.append(other); state.counts["joins"] += 1
    d["omega"] = list(state.omega)
    if spent < cfg.min_green:
        return "EXTEND", "minimum green", "none", d
    if spent >= cfg.max_green:
        state.counts["forced"] += 1
        return "FORCE_SWITCH", f"maximum green ({cfg.max_green:.0f} s) reached", "safety", d
    if state.omega:
        state.counts["stabilising"] += 1
        if state.omega[0] != green:
            state.counts["switch_stab"] += 1
            return "SWITCH", "stabilisation: the first phase waiting in Omega", "switch", d
        return "EXTEND", "stabilisation: serving the first phase of Omega", "none", d
    if not cfg.optimize:
        return "EXTEND", "no phase in Omega", "none", d
    pi_g = priority(n_g, tau_g, g_g)
    pi_o = priority(n_o, tau0, g_o, 0.0)                         # upper bound: the penalty only lowers it
    d["pi"] = {green: pi_g, other: pi_o}
    if pi_o <= pi_g:
        return "EXTEND", "the running phase has the higher priority", "none", d
    if n_g > EMPTY:                                               # Eq. 9, 15: penalty for ending the service of the running phase
        dw = sum(setup_waiting(cums_g[a], saturations[a], tau_g, tau0, cfg.step) for a in groups[green])
        penalty = dw / n_g
        if cfg.cap_penalty:
            penalty = min(penalty, tau0)
        pi_o = priority(n_o, tau0, g_o, penalty)
        d["pi"][other], d["tau_pen"] = pi_o, penalty
    if pi_o > pi_g:
        state.counts["switch_opt"] += 1
        return "SWITCH", "the other phase has the higher priority", "switch", d
    return "EXTEND", "the running phase has the higher priority", "none", d


def planned_changes(action, green, spent, details, cfg):
    """The plan the signal shares with its neighbours (shared plans): seconds from now to the end of the running green, and to the end
    of the other phase's anticipated green after it (then the running phase again)"""
    other = next(p for p in details["g"] if p != green)
    if action in ("SWITCH", "FORCE_SWITCH"):
        k = 0.0
    else:
        need = details["tau"][green] + details["g"][green]
        if details.get("omega") and details["omega"][0] == green:
            need = min(need, details["g_max"][green] - spent)
        k = min(max(need, cfg.min_green - spent, 1.0), cfg.max_green - spent)
    g_o = details["g"][other]
    g_o = min(max(g_o if math.isfinite(g_o) else cfg.max_green, cfg.min_green), cfg.max_green)
    k = max(k, 0.0)
    return [round(k, 1), round(k + cfg.yellow + g_o, 1)]


def decide(state, green, spent, queues, arrivals, saturations, groups, cfg, rates, capacities=None, plan=None):
    """The decision as network_sim's controllers return it (pressure_controller.Decision); plan: list that receives the shared plan"""
    from pressure_controller import Decision
    if green is None:
        return Decision("MAINTAIN", "yellow clearance in progress", "none")
    action, reason, kind, d = choose(state, green, spent, queues, arrivals, saturations, groups, cfg, rates, capacities)
    changes = planned_changes(action, green, spent, d, cfg)
    if plan is not None:
        plan[:] = changes
    return Decision(action, reason, kind, k1=int(math.ceil(changes[0])))
