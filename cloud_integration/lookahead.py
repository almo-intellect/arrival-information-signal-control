"""
Look-ahead switching for one light (rolling horizon).

At every decision, simulate the next `horizon` seconds for every allowed plan:
    keep the current green until k1, yellow, give the other direction green until k2,
    yellow, return (or never switch / never return within the horizon),
under min/max green, and follow the plan with the least total waiting (car-seconds,
plus a charge for cars still queued at the end). Only the first step is executed; the
plan is recomputed a second later. Each approach keeps its own queue and discharges
at its own saturation flow while its direction has green.

The arrival profile (cars reaching each approach's stop line, per second) comes from
what the controller knows: the stop-line zone only, the true positions of the cars on
each approach, or a forecast.
"""

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional

import numpy as np

from pressure_controller import Decision
from traffic_features import BIN_SECONDS, GROUP_NAMES, GROUPS


@dataclass
class LookaheadConfig:
    horizon: int = 40  # s simulated ahead
    saturation: float = 1.0  # cars/s one approach (2 lanes) discharges on green
    startup: int = 2  # s before a new green discharges
    yellow: int = 3
    # Per group, the seconds from the end of its green to the other group's green (yellow, or with a
    # pedestrian crossing clearance + yellow); default: `yellow` both ways
    transitions: Optional[Dict[str, int]] = None
    terminal: float = 15.0  # s charged per car still queued at the horizon
    min_green: float = 10.0
    max_green: float = 50.0
    forecast_weight: float = 1.0  # how much a forecast car counts (forecasts are coarse and imperfect)


@lru_cache(maxsize=4096)
def _plans(earliest: int, latest: int, allow_keep: bool, startup_left: int, horizon: int, yellow: int,
           startup: int, min_green: int, max_green: int, back: Optional[int] = None):
    """
    Serving masks for every plan: (k1 per plan, serve_current [P,H], serve_other [P,H])

    `yellow` is the transition out of the current green, `back` the one out of the other green
    (default: the same).
    """
    back = yellow if back is None else back
    rows_k1, rows_cur, rows_oth = [], [], []
    t = np.arange(horizon)

    def add(k1, k2):
        cur = (t < k1) & (t >= startup_left)
        start = k1 + yellow
        stop = horizon if k2 is None else k2
        oth = (t >= start + startup) & (t < stop)
        if k2 is not None:
            cur = cur | (t >= k2 + back + startup)
        rows_k1.append(k1)
        rows_cur.append(cur)
        rows_oth.append(oth)

    for k1 in range(earliest, min(latest, horizon - 1) + 1):
        start = k1 + yellow
        for k2 in range(start + min_green, min(horizon - 1, start + max_green) + 1):
            add(k1, k2)
        if horizon - start <= max_green:
            add(k1, None)
    if allow_keep:
        rows_k1.append(horizon)
        rows_cur.append(t >= startup_left)
        rows_oth.append(np.zeros(horizon, bool))
    return np.array(rows_k1), np.array(rows_cur, float), np.array(rows_oth, float)


def plan_costs(queues: np.ndarray, arrivals: np.ndarray, serve_cur: np.ndarray, serve_oth: np.ndarray,
               cfg: LookaheadConfig, saturations: Optional[np.ndarray] = None, n_cur: int = 2) -> np.ndarray:
    """
    Total waiting per plan

    Args:
        queues: [A] cars queued per approach (the current group's n_cur approaches first)
        arrivals: [A, H] cars reaching each approach's stop line per second
        saturations: [A] cars/s each approach discharges on green (default: cfg.saturation for all)
        n_cur: approaches in the current green group
    """
    sat = np.full(len(queues), cfg.saturation) if saturations is None else np.asarray(saturations, float)
    q = np.tile(queues.astype(float), (serve_cur.shape[0], 1))
    cost = np.zeros(serve_cur.shape[0])
    for s in range(cfg.horizon):
        q += arrivals[:, s]
        cur = sat[None, :n_cur] * serve_cur[:, s:s + 1]
        oth = sat[None, n_cur:] * serve_oth[:, s:s + 1]
        q[:, :n_cur] -= np.minimum(q[:, :n_cur], cur)
        q[:, n_cur:] -= np.minimum(q[:, n_cur:], oth)
        cost += q.sum(axis=1)
    return cost + cfg.terminal * q.sum(axis=1)


def zone_profile(zone: Dict[str, dict], zone_travel, horizon: int,
                 inflow: Optional[Dict[str, np.ndarray]] = None, weight: float = 1.0):
    """
    Queues and per-second arrivals per approach from the stop-line zone, plus forecast
    inflow at its entrance (scaled by `weight`) reaching the stop line zone_travel later
    (zone_travel: seconds, one value or one per approach)
    """
    queues, arrivals = {}, {}
    for a in zone:
        travel = zone_travel[a] if isinstance(zone_travel, dict) else zone_travel
        span = max(1, math.ceil(travel))
        per_second = np.zeros(horizon)
        per_second[:min(span, horizon)] += zone[a]["moving"] / span
        if inflow is not None:
            for k, cars in enumerate(inflow[a]):
                start = int(k * BIN_SECONDS + travel)
                if start >= horizon:
                    break
                per_second[start:min(start + BIN_SECONDS, horizon)] += weight * cars / BIN_SECONDS
        queues[a] = zone[a]["queue"]
        arrivals[a] = per_second
    return queues, arrivals


def decide_lookahead(green: Optional[str], spent: float, queues: Dict[str, float], arrivals: Dict[str, np.ndarray],
                     cfg: LookaheadConfig, local: Optional[tuple] = None,
                     saturations: Optional[Dict[str, float]] = None,
                     groups: Optional[Dict[str, list]] = None) -> Decision:
    """
    Args:
        green: the group with green now (None during yellow)
        spent: seconds in the current phase
        queues / arrivals: what the controller knows, per approach
        local: (queues, arrivals) from the stop-line zone only; if given, the decision is
               flagged prediction-driven when the zone-only plan would differ
        saturations: cars/s per approach on green (default cfg.saturation: 2 lanes)
        groups: the light's two phase groups, group -> approaches (default: the arterial's NS/EW)
    """
    if green is None:
        return Decision("MAINTAIN", "yellow clearance in progress", "none")
    groups = groups or GROUPS
    choice = _best(green, spent, queues, arrivals, cfg, saturations, groups)
    decision = _decision(green, spent, choice, cfg, groups)
    decision.k1 = choice
    if local is not None:
        plain = _best(green, spent, local[0], local[1], cfg, saturations, groups)
        if (plain == 0) != (choice == 0):
            decision.forecast_driven = True
            decision.kind = "switch" if choice == 0 else "extend"
            decision.reason += " (prediction)"
    return decision


def _other(groups, green) -> str:
    return next(g for g in groups if g != green)


def _best(green, spent, queues, arrivals, cfg, saturations=None, groups=None) -> int:
    groups = groups or GROUPS
    order = list(groups[green]) + list(groups[_other(groups, green)])
    sat = None if saturations is None else np.array([saturations[a] for a in order])
    earliest = max(0, math.ceil(cfg.min_green - spent))
    latest = max(earliest, math.floor(cfg.max_green - spent))
    allow_keep = spent + cfg.horizon <= cfg.max_green
    startup_left = max(0, int(math.ceil(cfg.startup - spent)))
    other = _other(groups, green)
    leave = cfg.transitions.get(green, cfg.yellow) if cfg.transitions else cfg.yellow
    back = cfg.transitions.get(other, cfg.yellow) if cfg.transitions else cfg.yellow
    k1, serve_cur, serve_oth = _plans(earliest, latest, allow_keep, startup_left, cfg.horizon, int(leave),
                                      cfg.startup, int(cfg.min_green), int(cfg.max_green), int(back))
    costs = plan_costs(np.array([queues[a] for a in order]), np.vstack([arrivals[a] for a in order]),
                       serve_cur, serve_oth, cfg, sat, n_cur=len(groups[green]))
    return int(k1[int(np.argmin(costs - 1e-6 * k1))])  # ties: switch later


def _decision(green, spent, k1, cfg, groups=None):
    red = _other(groups or GROUPS, green)
    g_name, r_name = GROUP_NAMES.get(green, green), GROUP_NAMES.get(red, red)
    if k1 == 0:
        if spent >= cfg.max_green:
            return Decision("FORCE_SWITCH", f"max green ({cfg.max_green:.0f} s) reached", "safety")
        return Decision("SWITCH", f"switching to {r_name} now waits least", "switch")
    if k1 >= cfg.horizon:
        return Decision("EXTEND", f"keeping {g_name} green: no better switch in the next {cfg.horizon} s", "none")
    return Decision("EXTEND", f"keeping {g_name} green: best switch in {k1} s", "none")
