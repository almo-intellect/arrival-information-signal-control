"""
The corrected look-ahead planner (campaign B). The original (lookahead.py, network_sim.py) stays as it is.

What differs from the original controller:
  1. a forecast is used at its age: seconds that have passed since it was issued are dropped (the original kept every
     forecast unshifted for 5 s, so arrivals came up to 4 s late and vehicles already in the zone counted twice);
  2. the yellow of the street's own programme is used (the original planned 3 s everywhere; one street has 5 s);
  3. discharge (rate, start-up loss, seconds of yellow still used) is measured in the simulator, not assumed;
  4. vehicles left at the horizon are charged the time it takes to serve them, not a flat 15 s;
  5. horizon long enough to use the whole 60-s forecast.
"""
import ctypes
import math
import os
import subprocess
import sys
from dataclasses import dataclass, replace

import numpy as np

from lookahead import LookaheadConfig, _decision, _other
from traffic_features import BIN_SECONDS

HERE = os.path.dirname(os.path.abspath(__file__))
_lib = None


def compiled(source):
    """The library's file name carries a fingerprint of its source, so that an outdated one is never used"""
    import hashlib
    with open(os.path.join(HERE, source), "rb") as f:
        return os.path.join(HERE, f"{source[:-2]}_{hashlib.sha256(f.read()).hexdigest()[:12]}.so")


def library():
    global _lib
    if _lib is None:
        path = compiled("planner.c")
        if not os.path.exists(path):
            tmp = f"{path}.{os.getpid()}"
            subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", tmp, os.path.join(HERE, "planner.c"), "-lm"], check=True)
            os.replace(tmp, path)
        _lib = ctypes.CDLL(path)
        d, i = ctypes.c_double, ctypes.c_int
        arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        _lib.plan.argtypes = [i, i, i, arr, arr, arr, i, i, i, d, i, i, d, d, i, i, i, d, arr]
        _lib.plan.restype = i
        _lib.plan_multi.argtypes = [i, i, i, arr, arr, arr, arr, arr, i, i, d, d, i, i, i, i, i, arr, np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")]
        _lib.plan_multi.restype = i
    return _lib


@dataclass
class Corrected(LookaheadConfig):
    """Settings of the corrected planner; the defaults reproduce the original planner for the same inputs"""
    clear: float = 0.0    # s of yellow in which moving vehicles still pass
    tail: int = 0         # 1: serve the vehicles left at the horizon, 0: flat `terminal` per vehicle
    levels: int = 0       # > 0: plans with up to this many changes of light inside the horizon (plan_multi)
    step: int = 2         # s between the candidate times of the second and later changes
    stop: float = 0.0     # s a vehicle loses by stopping, beyond its time in the queue
    use_age: bool = True
    own_yellow: bool = True


def best_switch(green, spent, queues, arrivals, cfg, saturations, groups, yellow=None, plan=None, rates=None):
    """Seconds until the change of light in the best plan, and its cost; plan: list that receives the times of all planned changes"""
    order = list(groups[green]) + list(groups[_other(groups, green)])
    n_cur, H = len(groups[green]), int(cfg.horizon)
    y = int(round(cfg.yellow if yellow is None else yellow))
    earliest = max(0, math.ceil(cfg.min_green - spent)); latest = max(earliest, math.floor(cfg.max_green - spent))
    best = np.zeros(1)
    if cfg.levels:
        changes = np.zeros(16, dtype=np.int32)
        k = library().plan_multi(H, n_cur, len(order), np.array([queues[a] for a in order], float), np.ascontiguousarray(np.vstack([arrivals[a] for a in order]), dtype=np.float64),
                                 np.array([saturations[a] for a in order], float), np.full(len(order), float(cfg.stop)), np.array([rates[a] if rates else 0.0 for a in order], float), int(rates is not None), int(spent), float(cfg.startup), float(cfg.clear), y,
                                 int(cfg.min_green), int(cfg.max_green), int(cfg.levels), int(cfg.step), best, changes)
        if plan is not None:
            plan[:] = [int(x) for x in changes if x >= 0]
        return k, float(best[0])
    k = library().plan(H, n_cur, len(order), np.array([queues[a] for a in order], float), np.ascontiguousarray(np.vstack([arrivals[a] for a in order]), dtype=np.float64),
                       np.array([saturations[a] for a in order], float), earliest, latest, int(spent + H <= cfg.max_green), max(0.0, cfg.startup - spent) if cfg.tail or cfg.clear else float(max(0, math.ceil(cfg.startup - spent))),
                       y, y, float(cfg.startup), float(cfg.clear), int(cfg.min_green), int(cfg.max_green), int(cfg.tail), float(cfg.terminal), best)
    return k, float(best[0])


def decide(green, spent, queues, arrivals, cfg, local=None, saturations=None, groups=None, yellow=None, plan=None, rates=None):
    """Same interface as lookahead.decide_lookahead"""
    from pressure_controller import Decision
    if green is None:
        return Decision("MAINTAIN", "yellow clearance in progress", "none")
    k, _ = best_switch(green, spent, queues, arrivals, cfg, saturations, groups, yellow, plan, rates)
    out = _decision(green, spent, k, cfg, groups)
    out.k1 = k
    if local is not None:
        plain, _ = best_switch(green, spent, local[0], local[1], cfg, saturations, groups, yellow)
        if (plain == 0) != (k == 0):
            out.forecast_driven, out.kind = True, "switch" if k == 0 else "extend"
    return out


def arrivals_from_zone(zone, travel, horizon, inflow=None, weight=1.0, age=0):
    """Queues and arrivals per second at the stop line: moving vehicles of the zone spread over the zone travel time, forecast
    vehicles at their bin minus the age of the forecast (the part of the first bin that has passed is dropped: they are in the zone)"""
    queues, arrivals = {}, {}
    for a in zone:
        t, span = travel[a], max(1, math.ceil(travel[a]))
        x = np.zeros(horizon); x[:min(span, horizon)] += zone[a]["moving"] / span
        if inflow is not None:
            rate = np.repeat(np.asarray(inflow[a], float) / BIN_SECONDS, BIN_SECONDS)[age:] * weight
            start = int(round(t)); room = horizon - start
            if room > 0:
                m = min(room, len(rate)); x[start:start + m] += rate[:m]
        queues[a], arrivals[a] = zone[a]["queue"], x
    return queues, arrivals


def stop_loss(speed, accel=2.6, decel=4.5):
    """Seconds a vehicle loses by braking to a stop and accelerating again, beyond the time it stands"""
    return speed / (2 * accel) + speed / (2 * decel)


def arrivals_from_positions(light, vehicles, horizon, speed_limit, accel=2.6, weight=1.0):
    """Queues and arrivals from the true positions: time to the stop line with acceleration to the speed limit"""
    queues, arrivals = {}, {}
    for a in light.approaches:
        x, q = np.zeros(horizon), 0
        for pos, v in vehicles.by_edge.get(light.edges[a], ()):
            if v < 0.1:
                q += 1; continue
            d, vm = max(light.lengths[a] - pos, 0.0), speed_limit
            v = min(v, vm); need = (vm * vm - v * v) / (2 * accel)
            t = (vm - v) / accel + (d - need) / vm if d > need else (math.sqrt(v * v + 2 * accel * d) - v) / accel
            if int(t) < horizon:
                x[int(t)] += 1.0 if d <= light.zone_lengths[a] else weight
        queues[a], arrivals[a] = q, x
    return queues, arrivals


def departures(light, approach, green, spent, changes, zone, inflow, age, cfg, saturation, yellow, seconds, behind=0.0):
    """Vehicles per second that approach `approach` sends over its stop line in the next `seconds` if the light follows its plan:
    `green` has been on for `spent` s, the light changes at the times `changes` (s from now; after the last one it stays)"""
    queues, arrivals = arrivals_from_zone(zone, light.zone_travel, seconds, inflow, 1.0, age)
    q, x, out = queues[approach] + behind, arrivals[approach], np.zeros(seconds)
    mine, share = approach in light.groups[green], np.zeros(seconds)
    edges = [0] + list(changes) + [10 ** 6]                  # green intervals alternate, beginning with the current one
    for n in range(len(edges) - 1):
        if (n % 2 == 0) != mine:
            continue
        begin = max(cfg.startup - spent, 0.0) if n == 0 else edges[n] + yellow + cfg.startup
        end = edges[n + 1] + cfg.clear
        s = np.arange(seconds); share += np.clip(np.minimum(end, s + 1) - np.maximum(begin, s), 0.0, 1.0)
    for s in range(seconds):
        q += x[s]; out[s] = min(q, saturation * min(share[s], 1.0)); q -= out[s]
    return out
