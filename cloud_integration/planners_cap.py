"""
P2, the capacity-aware look-ahead planner (Stage 1 of PLAN_GOOD_PAPER.md, item 1c). Started from a copy of planners.py; planners.py and
planner.c stay as they are. The search is planner_cap.c (a copy of planner.c with two added terms); the forecast term is SharedCapped below.

The three terms, each switched on by its own option letter in the options part of an arm (letters not used by campaign_b.py):

    L<w>   switching cost: every change of light costs  w x lost time x sum of the discharge rates of the approaches being served
           (the group that has the green until the change), i.e. the capacity lost at the change in vehicles, times w seconds per
           vehicle. Lost time = yellow + start-up loss - seconds of yellow still used (the planner's own values). The change implied
           by the end cost (the other group still has vehicles queued at the horizon) is charged as well.
    K<w>   the same, with w multiplied by min(Y / (1 - Y), 9), Y = measured flow-ratio sum of the signal (5-min average arrival rate at
           the zone's entry / discharge rate, largest approach of each group, summed over the two groups): nearly free well below
           capacity, up to 9 w near and above it. L and K exclude each other.
    E<W>   capped end cost: vehicles left at the horizon are served to the end, one group after the other (as option t), while traffic
           keeps arriving at its 5-min average rate for at most W seconds after the horizon. Replaces option c (campaign B's end cost
           with continuing arrivals, unstable near capacity because its cost grows as 1 / (discharge rate - arrival rate)).
    B[s]   storage-capped shared plans: the upstream signal's planned departures into the block are limited by the room left on the
           block (s x storage - vehicles on it + the vehicles this signal plans to send out of it); s = 1 if no number is given.
           Only for the arms that use shared plans (shared, truth).

Example arms (with Stage 0's maximum green):  none/h25/w1/aydt2K1E30/g70   shared/h60/w0.5/aydt4L2E60B/g70
The terms need the search over several changes of light (a digit in the options); with every term off the planner takes exactly the
decisions of planners.py (tests_planner_cap.py).
"""
import ctypes
import math
import os
import re
import subprocess
from dataclasses import dataclass, fields

import numpy as np

import planners as pl
from extra_forecasters import PRED
from lookahead import _decision, _other
from planners import Corrected, arrivals_from_positions, arrivals_from_zone, compiled, departures, stop_loss  # noqa: F401  (re-exported)
from shared_plans import JUNCTION, Shared
from traffic_features import BIN_SECONDS

HERE = os.path.dirname(os.path.abspath(__file__))
VEHICLE_SPACING = 7.5   # m per standing vehicle: length 5 m + minGap 2.5 m of the vType "car" in scenarios.py
LOAD_CAP = 9.0          # largest multiplier of the load-scaled switching cost (Y / (1 - Y) at Y = 0.9)
_lib = None


def library():
    global _lib
    if _lib is None:
        path = compiled("planner_cap.c")
        if not os.path.exists(path):
            tmp = f"{path}.{os.getpid()}"
            subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", tmp, os.path.join(HERE, "planner_cap.c"), "-lm"], check=True)
            os.replace(tmp, path)
        _lib = ctypes.CDLL(path)
        d, i = ctypes.c_double, ctypes.c_int
        arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        ints = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        _lib.plan.argtypes = [i, i, i, arr, arr, arr, i, i, i, d, i, i, d, d, i, i, i, d, arr]
        _lib.plan.restype = i
        _lib.plan_multi.argtypes = [i, i, i, arr, arr, arr, arr, arr, i, i, d, d, i, i, i, i, i, arr, ints]
        _lib.plan_multi.restype = i
        _lib.plan_multi_cap.argtypes = [i, i, i, arr, arr, arr, arr, arr, i, i, d, d, i, i, i, i, i, d, d, arr, d, arr, ints]
        _lib.plan_multi_cap.restype = i
        _lib.end_cost_capped.argtypes = [i, i, arr, arr, arr, d, i, d, d, d]
        _lib.end_cost_plain.argtypes = [i, i, arr, arr, i, d, d, d]
        _lib.end_cost_flow.argtypes = [i, i, arr, arr, arr, i, d, d, d]
        for f in (_lib.end_cost_capped, _lib.end_cost_plain, _lib.end_cost_flow):
            f.restype = d
    return _lib


@dataclass
class Capacity(Corrected):
    """Settings of the capacity-aware planner: those of the corrected planner plus the new terms (all off by default)"""
    switch_weight: float = 0.0   # s per vehicle of capacity lost at a change (L or K)
    switch_load: bool = False    # K: the weight grows with the measured flow-ratio sum
    end_window: float = 0.0      # E: s after the horizon during which traffic keeps arriving (0: off)
    storage: float = 0.0         # B: share of the block's storage that the shared plans may fill (0: off)

    @property
    def any_term(self):
        return self.switch_weight > 0 or self.end_window > 0


TERM = re.compile(r"([LKEB])(\d+(?:\.\d+)?)?")


def split_options(options):
    """('aydt4K1E30B', ...) -> ('aydt4', {'switch_weight': 1.0, 'switch_load': True, 'end_window': 30.0, 'storage': 1.0}): the options that
    campaign_b.py knows, and the settings of the new terms. The new letters and their numbers are removed, so that campaign_b.py's own
    checks (letters, and the first digit = number of changes) see exactly the options of P1."""
    terms, rest, pos = {}, [], 0
    for m in TERM.finditer(options):
        rest.append(options[pos:m.start()]); pos = m.end()
        letter, value = m.group(1), m.group(2)
        if letter in "LKE" and value is None:
            raise ValueError(f"option {letter} needs a number: {options}")
        if letter in "LK":
            if "switch_weight" in terms:
                raise ValueError(f"options L and K exclude each other: {options}")
            terms.update(switch_weight=float(value), switch_load=letter == "K")
        elif letter == "E":
            terms["end_window"] = float(value)
        else:
            terms["storage"] = 1.0 if value is None else float(value)
    rest.append(options[pos:])
    return "".join(rest), terms


def flow_ratio_sum(rates, saturations, groups):
    """Measured flow-ratio sum Y of one signal: per group the largest arrival rate / discharge rate of its approaches, summed"""
    return sum(max((rates[a] / saturations[a] if saturations[a] > 0 else 0.0) for a in members) for members in groups.values())


def load_factor(Y, cap=LOAD_CAP):
    """Y / (1 - Y), at most `cap` (also for Y >= 1)"""
    return cap if Y >= 1.0 else min(Y / (1.0 - Y), cap)


def switching_costs(cfg, sat_order, n_cur, yellow, load=None):
    """Vehicle-seconds charged for a change made while the current / the other group has the green"""
    if cfg.switch_weight <= 0:
        return 0.0, 0.0
    weight = cfg.switch_weight
    if cfg.switch_load:
        if load is None:
            raise ValueError("the load-scaled switching cost (K) needs the measured flow-ratio sum")
        weight *= load_factor(load)
    lost = max(yellow + cfg.startup - cfg.clear, 0.0)
    return weight * lost * float(np.sum(sat_order[:n_cur])), weight * lost * float(np.sum(sat_order[n_cur:]))


def best_switch(green, spent, queues, arrivals, cfg, saturations, groups, yellow=None, plan=None, rates=None, load=None):
    """Seconds until the change of light in the best plan, and its cost; plan: list that receives the times of all planned changes.
    As planners.best_switch; with the new terms off the same C code paths are taken (plan_multi_cap performs plan_multi's operations)."""
    order = list(groups[green]) + list(groups[_other(groups, green)])
    n_cur, H = len(groups[green]), int(cfg.horizon)
    y = int(round(cfg.yellow if yellow is None else yellow))
    earliest = max(0, math.ceil(cfg.min_green - spent)); latest = max(earliest, math.floor(cfg.max_green - spent))
    best = np.zeros(1)
    terms = isinstance(cfg, Capacity) and cfg.any_term
    if cfg.levels:
        sat = np.array([saturations[a] for a in order], float)
        rate = np.array([rates[a] if rates else 0.0 for a in order], float)
        window = cfg.end_window if isinstance(cfg, Capacity) else 0.0
        if window > 0 and rates is None:
            raise ValueError("the capped end cost (E) needs the measured arrival rates")
        sw_cur, sw_oth = switching_costs(cfg, sat, n_cur, y, load) if terms else (0.0, 0.0)
        changes = np.zeros(16, dtype=np.int32)
        k = library().plan_multi_cap(H, n_cur, len(order), np.array([queues[a] for a in order], float), np.ascontiguousarray(np.vstack([arrivals[a] for a in order]), dtype=np.float64),
                                     sat, np.full(len(order), float(cfg.stop)), rate, int(rates is not None), int(spent), float(cfg.startup), float(cfg.clear), y,
                                     int(cfg.min_green), int(cfg.max_green), int(cfg.levels), int(cfg.step), float(sw_cur), float(sw_oth), rate, float(window), best, changes)
        if plan is not None:
            plan[:] = [int(x) for x in changes if x >= 0]
        return k, float(best[0])
    if terms:
        raise ValueError("the capacity-aware terms need the search over several changes of light (a digit in the options)")
    k = library().plan(H, n_cur, len(order), np.array([queues[a] for a in order], float), np.ascontiguousarray(np.vstack([arrivals[a] for a in order]), dtype=np.float64),
                       np.array([saturations[a] for a in order], float), earliest, latest, int(spent + H <= cfg.max_green), max(0.0, cfg.startup - spent) if cfg.tail or cfg.clear else float(max(0, math.ceil(cfg.startup - spent))),
                       y, y, float(cfg.startup), float(cfg.clear), int(cfg.min_green), int(cfg.max_green), int(cfg.tail), float(cfg.terminal), best)
    return k, float(best[0])


def decide(green, spent, queues, arrivals, cfg, local=None, saturations=None, groups=None, yellow=None, plan=None, rates=None, load=None):
    """Same interface as planners.decide, plus `load` (measured flow-ratio sum, for K)"""
    from pressure_controller import Decision
    if green is None:
        return Decision("MAINTAIN", "yellow clearance in progress", "none")
    k, _ = best_switch(green, spent, queues, arrivals, cfg, saturations, groups, yellow, plan, rates, load)
    out = _decision(green, spent, k, cfg, groups)
    out.k1 = k
    if local is not None:
        plain, _ = best_switch(green, spent, local[0], local[1], cfg, saturations, groups, yellow, None, rates, load)
        if (plain == 0) != (k == 0):
            out.forecast_driven, out.kind = True, "switch" if k == 0 else "extend"
    return out


# ---------------------------------------------------------------- B: storage-capped shared plans

def cap_entries(flow, out, room, release):
    """Vehicles per second that can enter a block: `flow` would enter (the upstream signal's planned departures into it), `out` leave it
    at the downstream stop line (this signal's planned departures), `room` vehicles fit now. Vehicles that cannot enter wait upstream and
    enter as soon as there is room, at most `release` vehicles per second (or the planned flow of that second, if larger)."""
    flow, out = np.asarray(flow, float), np.asarray(out, float)
    entered, backlog, done, left = np.zeros(len(flow)), 0.0, 0.0, 0.0
    for j in range(len(flow)):
        left += out[j] if j < len(out) else 0.0
        want = flow[j] + backlog
        free = max(room + left - done, 0.0)
        x = min(want, free, max(release, flow[j]))
        entered[j], done, backlog = x, done + x, want - x
    return entered


class SharedCapped(Shared):
    """The shared plans (shared_plans.Shared) with the upstream signal's planned departures capped by the room on the block (term B).
    The forecast is that of Shared, line by line, except the capped flow; with a storage too large to bind it equals Shared's exactly.
    Vehicles on the block = vehicles in the stop-line zone + (counted at the far loop - counted at the zone's entry, since the start);
    exact without loop faults. Without a plan of this signal (no departures to subtract) the forecast is left uncapped.
    `capped` counts the (signal, approach, forecast) cases in which the cap changed the forecast."""

    def __init__(self, share=1.0, spacing=VEHICLE_SPACING):
        super().__init__()
        self.share, self.spacing, self.capped = share, spacing, 0
        self.name = f"sharedcapped{share:g}"

    def storage(self, run, light, a):
        far = run.network.get("far_pos") or 15.0
        return self.share * light.lane_counts[a] * max(light.lengths[a] - far, 0.0) / self.spacing

    @staticmethod
    def on_block(run, light, a):
        rows = light.bins[a]
        between = max(sum(r[1] for r in rows) - sum(r[0] for r in rows), 0.0)
        return run.zones[light.tl][a]["cars"] + between

    def predict_network(self, lights):
        out = {light.tl: None for light in lights}
        histories = [light.history(self.seq_length) for light in lights]
        if any(h is None for h in histories):
            return out
        run, seconds, sent = self.run, (PRED + 1) * BIN_SECONDS, {}
        now = run.now
        for light in lights:                                   # what every light plans to send
            plan = run.plans.get(light.tl)
            if plan is None:
                continue
            old = self.last.get(light.tl)
            shift = now - plan["time"]
            changes = [c - shift for c in plan["changes"]]
            if self.flat:
                changes = changes[:1]
            for a in light.approaches:
                sent[(light.tl, a)] = pl.departures(light, a, plan["green"], plan["spent"] + shift, changes, run.zones[light.tl], old, BIN_SECONDS, run.corrected,
                                                    run.saturations[light.tl][a], run.yellow, seconds, run.queue_behind(light, a) if "q" in run.options else 0.0)
        for light, h in zip(lights, histories):
            h = np.asarray(h, dtype=np.float64); out[light.tl] = {}
            for i, a in enumerate(light.approaches):
                travel, speed = h[i, -1, self.travel], run.network["speed"]
                recent = h[i, -6:, self.arrivals].mean() / BIN_SECONDS
                lag, total = int(round(travel)), PRED * BIN_SECONDS
                far = np.repeat(h[i, :, self.far] / BIN_SECONDS, BIN_SECONDS)
                x = np.full(total, recent)
                x[:min(lag, total)] = far[len(far) - lag:][:total] if lag else 0
                up = light.upstream[a]
                if up is not None and (up["tl"], up["approach"]) in sent:
                    gap = int(round((JUNCTION + run.network["far_pos"]) / speed))   # stop line to upstream loop
                    upstream = next(l for l in lights if l.tl == up["tl"])
                    side = up.get("side") or [b for members in upstream.groups.values() if up["approach"] not in members for b in members]
                    turn = run.turn_share                            # known from a turning count: arterial vehicles turn at one of the lights
                    flow = (1 - turn / len(lights)) * sent[(up["tl"], up["approach"])] + sum(turn / 2 * sent[(up["tl"], b)] for b in side)
                    own = sent.get((light.tl, a))                    # the only change against Shared: the room on the block
                    if own is not None:
                        capped = cap_entries(flow, own, self.storage(run, light, a) - self.on_block(run, light, a), run.saturations[up["tl"]][up["approach"]])
                        self.capped += bool(np.any(capped < flow - 1e-9))
                        flow = capped
                    begin = lag
                    later = np.concatenate([np.full(gap, flow[0]), flow])
                    n = max(0, total - begin); x[begin:begin + n] = later[:n]
                out[light.tl][a] = x.reshape(PRED, BIN_SECONDS).sum(axis=1).astype(np.float32)
        self.last = out
        return out


# ---------------------------------------------------------------- hooks for the runner (campaign_b.py or the Stage-1 runner)

def measured_rates(light, bins=60):
    """Average arrival rate at the zone's entry over the last `bins` 5-s bins, per approach (vehicles/s), as campaign_b's option c"""
    return {a: (sum(r[0] for r in light.bins[a][-bins:]) / (BIN_SECONDS * min(len(light.bins[a]), bins)) if light.bins[a] else 0.0) for a in light.approaches}


def split_all(options):
    """The options part of an arm -> (options campaign_b.py knows, P2 terms or None, P3 settings or None)"""
    import c_selfcontrol
    base, cap = split_options(options)
    base, sc = c_selfcontrol.split_options(base)
    if cap and sc:
        raise ValueError(f"self-control (X) does not use the planner's terms (L, K, E, B): {options}")
    return base, cap or None, sc or None


def setup_run(run):
    """Called at the end of RunB.setup() when run.cap_terms or run.selfcontrol is set (by run_job, from split_all)"""
    terms = getattr(run, "cap_terms", None) or {}
    if terms:
        planner = {k: v for k, v in terms.items() if k != "storage"}
        run.corrected = Capacity(**{**{f.name: getattr(run.corrected, f.name) for f in fields(run.corrected)}, **planner})
        if terms.get("storage"):
            if not isinstance(run.forecaster, Shared):
                raise ValueError("B (storage-capped shared plans) needs an arm with the shared plans (shared or truth)")
            if not isinstance(run.forecaster, SharedCapped):
                run.forecaster = SharedCapped(terms["storage"])
                run.forecaster.bind(run)
    sc_terms = getattr(run, "selfcontrol", None)
    if sc_terms:
        import c_selfcontrol as sc
        run.sc_cfg = sc.SelfControlConfig(T=sc_terms["T"], T_max=sc_terms["T_max"], min_green=float(run.rules.min_green), max_green=float(run.rules.max_green),
                                          yellow=float(run.yellow), startup=float(run.corrected.startup), clear=float(run.corrected.clear),
                                          horizon=int(run.horizon), forecast_weight=float(run.weight))
        run.sc_state = {light.tl: sc.State() for light in run.lights}


def policy_decide(run, light, green, spent, queues, arrivals, cfg, sat, groups, changes, rates, waiting, fallback=None):
    """Replaces the call of planners.decide in RunB._decide: P3 (self-control), P2 (capacity-aware planner), otherwise planners.decide
    with the same arguments as before. queues: with the spillback vehicles added (as passed to planners.decide)."""
    if getattr(run, "selfcontrol", None) and not waiting:
        import c_selfcontrol as sc
        return sc.decide(run.sc_state[light.tl], green, spent, queues, arrivals, sat, groups, run.sc_cfg, measured_rates(light), run.saturations[light.tl], plan=changes)
    if getattr(run, "cap_terms", None) and not waiting and isinstance(cfg, Capacity):
        need = cfg.end_window > 0 or (cfg.switch_weight > 0 and cfg.switch_load)
        measured = measured_rates(light) if need else None
        load = flow_ratio_sum(measured, run.saturations[light.tl], groups) if cfg.switch_weight > 0 and cfg.switch_load else None
        return decide(green, spent, queues, arrivals, cfg, saturations=sat, groups=groups, yellow=run.yellow, plan=changes,
                      rates=measured if cfg.end_window > 0 else rates, load=load)
    return (fallback or pl.decide)(green, spent, queues, arrivals, cfg, saturations=sat, groups=groups, yellow=run.yellow, plan=changes, rates=rates)
