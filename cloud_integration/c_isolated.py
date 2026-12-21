"""
Isolated signals of Stage 2 (N-i), detection-range arms and the clairvoyant long-horizon reference (plan PLAN_GOOD_PAPER.md,
section 6, Stage 2). Nothing here has been run in SUMO yet; the machine test is tests_stage2_networks.py --machine.

NETWORKS (built by c_networks.py into stage2_networks/<name>/; one two-phase signal J0, 2 lanes per direction everywhere)
    ni_random50    50 km/h, random (Poisson) arrivals on all four approaches
    ni_platoon50   50 km/h, the main-street arrivals platooned by a fixed-time feeder signal 350 m upstream on both main
                   approaches (FW, FE); the cross street random
    ni_slow30      30 km/h, random arrivals
    ni_fast70      70 km/h, random arrivals
  Every approach is APPROACH = 700 m long from the network edge (ni_platoon50: 350 m from the feeder plus 350 m before it),
  so that the longest detection range (600 m) lies on the network. The stop-line zone is 80 m as on every street. The
  upstream loop lies 15 m after the start of the block on the feeder approaches (as on the arterials) and FAR_FROM_STOP =
  324 m before the stop line elsewhere (the position it has on the 350-m feeder block), so that the loop-based forecasts see
  the same distance on every isolated approach. Edge names keep the names scenarios.arterial_routes expects (W_J0, J0_E,
  E_J0, J0_W, NE0_N0, ...), so the existing route writers work unchanged; on ni_platoon50 the edges W_J0 and E_J0 are the
  entry edges before the feeders and J0's main approaches are FW_J0 and FE_J0 (network.json says so).
  The feeder runs a fixed 90-s programme: the links towards J0 have 74 s green, 3 s yellow and 13 s red; the links leaving
  J0 stay green, so that the feeder adds no delay that depends on J0's controller. Offsets 0 s (FW) and 37 s (FE). At 100%
  of J0's capacity (campaign_b.capacity_plan) the main-street flow ratio is 0.69 per lane; the feeder's effective green ratio
  is about 0.81, so it stays below saturation even with a day factor of 1.1 (degree of saturation about 0.93).

ARMS (campaign_b grammar, kind first; settings are PROPOSALS until CAMPAIGN_C fixes them from Stage 1)
    range<m>/h40/w1/aydt3/g70   the look-ahead controller (P1) fed the exact positions and speeds of the vehicles within <m> m
                                of the stop line on each approach (m in RANGES = 40, 80, 150, 300, 600), as a sensor of that
                                range would report them; nothing beyond. Stopped vehicles within range form the queue, moving
                                ones arrive at the stop line after accelerating to the speed limit (the formula of
                                planners.arrivals_from_positions; identical to it when the range covers the approach edge).
                                Vehicles beyond a feeder are released by a point-queue model of the feeder's known programme.
    clair/h120/w1/aydt6/g70     the CLAIRVOYANT LONG-HORIZON REFERENCE: the existing exact search of planner.c (plan_multi,
                                branch and bound over all switching times, here up to 6 changes in 120 s) fed every vehicle on
                                the approach chain (no range limit) plus every vehicle of the explicit route file that has not
                                yet entered the network (known future insertions). It is a reference, not an optimum: the
                                planner's point-queue model, its 120-s horizon and the travel times are approximations, and
                                vehicles not yet inserted travel at FREE_SPEED_SHARE x the speed limit (SUMO draws each
                                vehicle's speed factor at insertion), unless a file of measured speed factors is given.
                                Needs explicit-vehicle route files (c_routes.py); run-time flows cannot be known in advance.

HOOKS (no existing file changes)
    RunClass = make_run_class(campaign_b.make_run_class())       # or wrap the pedestrian class too; campaign_c.py builds the classes
    run = RunClass("optimizer", "heavy", seed, ..., base_program="0")   # exactly as campaign_b.run_job builds a run
    configure(run, kind, route_file)                             # kind = parse(arm)["kind"], e.g. "range300" or "clair"
    then the rest of campaign_b.run_job unchanged (max green g70, options, horizon, weight).
"""
import bisect
import math
import os
import sys
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ISOLATED = {   # name -> design (c_networks builds them)
    "ni_random50": {"kmh": 50, "feeder": None},
    "ni_platoon50": {"kmh": 50, "feeder": 350.0},
    "ni_slow30": {"kmh": 30, "feeder": None},
    "ni_fast70": {"kmh": 70, "feeder": None},
}
APPROACH = 700.0          # m from the network edge to the signal on every approach
FAR_FROM_STOP = 324.0     # m: upstream loop before the stop line on approaches without a feeder
FEEDER = {"cycle": 90, "green": 74, "yellow": 3, "red": 13, "offsets": {"FW": 0, "FE": 37}}
RANGES = (40, 80, 150, 300, 600)
RANGE_ARMS = [f"range{r}/h40/w1/aydt3/g70" for r in RANGES]       # proposal; settings of P1's truth arm in Stage 0
CLAIR_ARM = "clair/h120/w1/aydt6/g70"                            # proposal; levels and step to be fixed after the timing pilot
FREE_SPEED_SHARE = 0.96   # E[min(f, 1)] for SUMO's default speed factor f ~ N(1, 0.1) truncated [0.2, 2] [assumption, checked on the machine]
ACCEL = 2.6               # m/s2, the vehicles' acceleration (scenarios.car_type)
CAR_LENGTH = 5.0          # m: departPos "base" puts the vehicle's front this far into its first edge


def is_view_arm(kind: str) -> bool:
    return kind == "clair" or (kind.startswith("range") and kind[5:].isdigit())


# ------------------------------------------------------------------ feeder programme (used by c_networks)

def feeder_phases(links: List[dict], inbound_edges, cycle=FEEDER["cycle"], green=FEEDER["green"], yellow=FEEDER["yellow"],
                  red=FEEDER["red"]) -> List[Tuple[float, str]]:
    """Fixed programme of a feeder: links leaving an inbound edge cycle green/yellow/red, all other links stay green"""
    if green + yellow + red != cycle:
        raise ValueError("feeder phases must add up to the cycle")
    n = 1 + max(link["index"] for link in links)
    inbound = [False] * n
    for link in links:
        inbound[link["index"]] = link["from"] in inbound_edges
    return [(float(green), "G" * n), (float(yellow), "".join("y" if i else "G" for i in inbound)),
            (float(red), "".join("r" if i else "G" for i in inbound))]


def green_windows(phases: List[Tuple[float, str]], link: int, phase_now: int, remaining: float, span: float,
                  clear: float = 0.0) -> List[Tuple[float, float]]:
    """
    Intervals (s from now) in the next `span` s during which link `link` may discharge, from the phase running now and the
    seconds it has left; `clear` s of the following yellow still count (vehicles that cannot stop any more).
    """
    out, t, k, first = [], 0.0, phase_now, True
    while t < span:
        duration = remaining if first else float(phases[k][0])
        first = False
        if phases[k][1][link] in "Gg":
            nxt = phases[(k + 1) % len(phases)][1][link]
            end = t + duration + (clear if nxt in "yY" else 0.0)
            if out and abs(out[-1][1] - t) < 1e-9:
                out[-1] = (out[-1][0], end)
            else:
                out.append((t, end))
        t += duration
        k = (k + 1) % len(phases)
    return out


def release_times(arrivals: List[float], windows: List[Tuple[float, float]], headway: float, startup: float) -> List[float]:
    """
    Point queue at a fixed-time signal: arrivals (s from now, sorted; 0 for vehicles already standing, in queue order) leave
    at the earliest moment that lies in a green window, `headway` s after the vehicle before them; the first vehicle of a
    queue that has waited through red leaves `startup` s after the green begins. Returns the release times (inf if beyond
    the last window).
    """
    out, last = [], -math.inf
    for a in arrivals:
        t = max(a, last + headway)
        while True:
            w = next((x for x in windows if x[1] > t), None)
            if w is None:
                t = math.inf
                break
            if t < w[0]:                       # red when it gets there: waits for the green
                t = max(w[0] + startup, last + headway)
            if t < w[1]:
                break
            t = w[1]                           # green over before its turn: next window
        out.append(t)
        last = t
    return out


def time_to_stop(distance: float, speed: float, limit: float, accel: float = ACCEL) -> float:
    """Seconds to cover `distance` m starting at `speed`, accelerating to `limit` (planners.arrivals_from_positions)"""
    d, vm = max(distance, 0.0), limit
    v = min(speed, vm)
    need = (vm * vm - v * v) / (2 * accel)
    return (vm - v) / accel + (d - need) / vm if d > need else (math.sqrt(v * v + 2 * accel * d) - v) / accel


# ------------------------------------------------------------------ vehicles not yet inserted

def scheduled_vehicles(route_file: str) -> List[tuple]:
    """(depart, id, first edge, departPos) of every explicit vehicle or trip in a route file, sorted by departure"""
    routes, out = {}, []
    for _, e in ET.iterparse(route_file, events=("end",)):
        if e.tag == "route" and e.get("id"):
            routes[e.get("id")] = e.get("edges").split()
        elif e.tag in ("vehicle", "trip"):
            if e.tag == "trip":
                first = e.get("from")
            else:
                inner = e.find("route")
                first = (inner.get("edges").split() if inner is not None else routes[e.get("route")])[0]
            pos = e.get("departPos")
            try:
                pos = float(pos)
            except (TypeError, ValueError):
                pos = CAR_LENGTH            # "base" or missing
            out.append((float(e.get("depart")), e.get("id"), first, pos))
            e.clear()
        elif e.tag == "flow":
            raise ValueError(f"{route_file} has run-time flows; the clairvoyant reference needs explicit vehicles (c_routes.py)")
    out.sort()
    return out


# ------------------------------------------------------------------ the view: queues and arrivals from exact positions

class ArrivalView:
    """
    Queues and arrivals per second at the stop line of each approach, from the exact positions within `range_m` of the stop
    line (None: the whole approach chain), plus, if `scheduled` is given, the vehicles that will enter the network.
    """

    def __init__(self, range_m: Optional[float] = None, scheduled: Optional[List[tuple]] = None,
                 speed_factors: Optional[Dict[str, float]] = None, free_share: float = FREE_SPEED_SHARE):
        self.range_m, self.scheduled, self.speed_factors, self.free_share = range_m, scheduled, speed_factors or {}, free_share
        self.departed, self.time, self.windows = set(), None, {}
        self.departs = [v[0] for v in scheduled] if scheduled else []

    def bind(self, run):
        import campaign_b as b
        self.run = run
        self.feeders = {f["tl"]: f for f in run.network.get("feeders", [])}
        rate, loss, clear = b.discharge(run.network["speed"])
        self.feeder_model = {tl: {"headway": 1.0 / (rate * f["lanes"]), "startup": loss, "clear": clear} for tl, f in self.feeders.items()}
        self.chains = {(spec["tl"], a): ap["chain"] for spec in run.network["intersections"] for a, ap in spec["approaches"].items()}
        if any(c is None for c in self.chains.values()):
            raise ValueError("this network has no approach chains (only the N-i networks have them)")
        self.first_edge = {el["edge"]: key for key, chain in self.chains.items() for el in chain}

    def step(self, now: float):
        """Once per simulated second: vehicles that entered, and the feeders' green windows"""
        if now == self.time:
            return
        import traci
        self.time = now
        if self.scheduled is not None:
            self.departed.update(traci.simulation.getDepartedIDList())
        for tl, f in self.feeders.items():
            remaining = traci.trafficlight.getNextSwitch(tl) - now
            self.windows[tl] = green_windows(f["phases"], f["inbound_link"], traci.trafficlight.getPhase(tl), remaining, 400.0,
                                             self.feeder_model[tl]["clear"])

    def upcoming(self, now: float, horizon: float) -> List[tuple]:
        """Vehicles of the route file that have not entered yet and are due before now + horizon"""
        if self.scheduled is None:
            return []
        lo, hi = bisect.bisect_left(self.departs, now - 900.0), bisect.bisect_right(self.departs, now + horizon)
        return [v for v in self.scheduled[lo:hi] if v[1] not in self.departed]

    def inputs(self, run, light, horizon: int, weight: float = 1.0, offset: float = 0.0):
        return approach_inputs(light, run.vehicles.by_edge, self.chains, run.network["speed"], horizon, weight, self.range_m,
                               self.upcoming(self.time, horizon), self.time, self.speed_factors, self.free_share,
                               self.feeder_model, self.windows, offset)


def approach_inputs(light, by_edge, chains, limit, horizon, weight, range_m, upcoming, now, speed_factors, free_share,
                    feeder_model, windows, offset=0.0):
    """
    Pure computation behind ArrivalView.inputs (tested without SUMO). offset > 0 (tests only): arrivals at the point `offset`
    m before the stop line instead of at the stop line; vehicles already past that point are left out.
    """
    queues, arrivals = {}, {}
    for a in light.approaches:
        chain, zone = chains[(light.tl, a)], light.zone_lengths[a]
        x, q = np.zeros(horizon), 0
        at_feeder: Dict[str, list] = {}

        def add(t, distance):
            if 0 <= t and int(t) < horizon:
                x[int(t)] += 1.0 if distance <= zone else weight

        by_name = {}
        for el in chain:
            by_name[el["edge"]] = el
            for pos, v in by_edge.get(el["edge"], ()):
                rest = max(el["length"] - pos, 0.0)
                distance = rest + el["to_stop"]
                if (range_m is not None and distance > range_m) or distance < offset:
                    continue
                if el.get("feeder") is None:
                    if v < 0.1:
                        q += 1
                    else:
                        add(time_to_stop(distance - offset, v, limit), distance)
                else:
                    t = 0.0 if v < 0.1 else time_to_stop(rest, v, limit)
                    at_feeder.setdefault(el["feeder"], []).append((t, -pos, el["to_stop"] - offset, distance))
        for depart, vid, first, pos in upcoming:
            el = by_name.get(first)
            if el is None:
                continue
            rest = max(el["length"] - pos, 0.0)
            distance = rest + el["to_stop"]
            free = limit * min(speed_factors.get(vid, free_share), 1.0)
            wait = max(depart - now, 0.0)
            if el.get("feeder") is None:
                add(wait + (distance - offset) / free, distance)
            else:
                at_feeder.setdefault(el["feeder"], []).append((wait + rest / free, -pos, el["to_stop"] - offset, distance))
        for tl, cars in at_feeder.items():
            cars.sort()
            model = feeder_model[tl]
            released = release_times([c[0] for c in cars], windows.get(tl, []), model["headway"], model["startup"])
            for (t_free, _, after, distance), t in zip(cars, released):
                if math.isinf(t):
                    continue
                stopped = t > t_free + 0.5
                add(t + (time_to_stop(after, 0.0, limit) if stopped else after / limit), distance)
        queues[a], arrivals[a] = q, x
    return queues, arrivals


# ------------------------------------------------------------------ the run class

def make_run_class(base):
    """Subclass of campaign_b's RunB (or of a subclass of it) that feeds the planner from an ArrivalView when run.view is set"""
    import network_sim as ns
    import planners as pl

    class IsolatedRun(base):
        view: Optional[ArrivalView] = None

        def setup(self):
            super().setup()
            if self.view is not None:
                if getattr(self, "vehicles", None) is None:
                    self.vehicles = ns.VehicleTable()
                self.view.bind(self)

        def step(self):
            """Review finding 4 (2026-12-18): the view records the vehicles that entered (getDepartedIDList) every simulated second,
            also in seconds where no decision reads it (yellow, all-red). Before, it was fed only from _decide after the yellow
            return, so vehicles that departed during a yellow second stayed in upcoming() for 900 s while already on the network
            (counted twice). ArrivalView.step is idempotent per second, so the call in _decide stays as it was."""
            out = super().step()
            if self.view is not None:
                self.view.step(self.now)
            return out

        def _decide(self, light, green, spent):
            if (self.view is None or green is None or self.now < self.start_forecast or self.pressure_rule
                    or "S" in self.options or "Q" in self.options):
                return super()._decide(light, green, spent)
            self.view.step(self.now)
            cfg, zone = self.corrected, self.zones[light.tl]
            sat = dict(self.saturations[light.tl])
            blocked = self.blocked(zone, light, green, spent)
            if any(blocked.values()):
                sat = {a: ns.BLOCKED_SATURATION if blocked.get(a) else sat[a] for a in sat}
                zone = {a: dict(z, queue=0, moving=0, cars=0) if blocked.get(a) else z for a, z in zone.items()}
            queues, arrivals = self.view.inputs(self, light, cfg.horizon, cfg.forecast_weight)
            rates = None
            if "c" in self.options:
                rates = {a: (sum(r[0] for r in light.bins[a][-60:]) / (ns.BIN_SECONDS * min(len(light.bins[a]), 60)) if light.bins[a] else 0.0)
                         for a in light.approaches}
            changes = []
            decision = pl.decide(green, spent, self.with_spillback(zone, queues), arrivals, cfg, saturations=sat, groups=light.groups,
                                 yellow=self.yellow, plan=changes, rates=rates)
            if cfg.levels:
                self.plans[light.tl] = {"time": self.now, "green": green, "spent": spent, "changes": changes}
            return decision

    return IsolatedRun


def configure(run, kind: str, route_file: Optional[str] = None, speed_factors: Optional[Dict[str, float]] = None):
    """Attach the view of a range or clairvoyant arm to a run built from make_run_class (before run.run())"""
    if kind == "clair":
        if not route_file:
            raise ValueError("the clairvoyant reference needs the run's explicit route file")
        run.view = ArrivalView(None, scheduled_vehicles(route_file.split(",")[0]), speed_factors)
    elif kind.startswith("range") and kind[5:].isdigit():
        run.view = ArrivalView(float(kind[5:]))
    else:
        raise ValueError(f"{kind} is no view arm")
    return run


def probe_speed_factors(network: dict, route_file: str, seed: int, end: float = 3600.0) -> Dict[str, float]:
    """
    Speed factor of every vehicle, read once it has entered, in a run of the network's base programme. Exact for the
    clairvoyant reference only if SUMO draws the speed factor independently of the signals; tests_stage2_networks.py checks
    that on the machine (two runs under different programmes must give the same factors). Not used by default.
    """
    import sumolib
    import traci
    out = {}
    traci.start([sumolib.checkBinary("sumo"), "-n", os.path.join(network["folder"], network["net_file"]), "-r", route_file,
                 "--seed", str(seed), "--end", str(end), "--no-step-log", "true", "--no-warnings", "true"])
    try:
        while traci.simulation.getTime() < end:
            traci.simulationStep()
            for vid in traci.simulation.getDepartedIDList():
                out[vid] = traci.vehicle.getSpeedFactor(vid)
    finally:
        traci.close()
    return out


# ------------------------------------------------------------------ explicit vehicles for the machine tests only

def write_test_routes(path: str, network: dict, percent: float, seed: int, end: float = 3600.0) -> int:
    """
    Explicit vehicles (Poisson, the rates of campaign_b.capacity_plan at `percent`) for the machine tests of this file. The
    Stage-2 runs use the route files of c_routes.py, not this.
    """
    import random
    import campaign_b as b
    import scenarios
    try:
        plan = b.capacity_plan(network, percent)
    except KeyError:   # a speed campaign_b.DISCHARGE lacks (before --discharge): the nearest measured speed, for test traffic only
        near = min(b.DISCHARGE, key=lambda k: abs(k - network["speed"] * 3.6))
        plan = b.capacity_plan(dict(network, speed=near / 3.6), percent)
    routes = scenarios.arterial_routes(len(network["intersections"]), 0.0)
    demand = {"eb": plan["eb"], "wb": plan["wb"]}
    for k in range(len(network["intersections"])):
        demand[f"sb{k}"] = demand[f"nb{k}"] = plan["cross"]
    rng, rows = random.Random(seed), []
    for name, (first, last, share) in routes.items():
        for i, (begin, stop, rate) in enumerate(demand[name]):
            t, k = float(begin), 0
            while True:
                t += rng.expovariate(rate * share)
                if t >= min(stop, end):
                    break
                rows.append((round(t, 2), f"{name}_{i}.{k}", first, last))
                k += 1
    rows.sort()
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<routes>", f"    {scenarios.car_type(network['speed'])}"]
    lines += [f'    <trip id="{vid}" type="car" depart="{d:.2f}" from="{a}" to="{z}" departLane="best" departSpeed="max"/>' for d, vid, a, z in rows]
    lines.append("</routes>")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return len(rows)
