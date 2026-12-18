"""
Several coordinated lights (V10): runs a network such as the arterial with one controller
per light, and compares it with fixed-time, green-wave and actuated control on the same cars.

Controllers (every light runs the same kind):
    fixed      the network's 42/3/42/3 program, no offsets
    greenwave  a tuned coordinated fixed-time plan: 60 s cycle, 32 s east-west / 22 s
               north-south green, alternating offsets (best of 24 plans on tuning seeds)
    actuated   SUMO's gap-based actuated control
    pressure   the V9 pressure rule, each light on its own stop-line zones
    optimizer  look-ahead optimizer (lookahead.py) on the light's own stop-line zones
    visu       the optimizer plus VISU's forecast of the cars the upstream light is sending
    tracked    the optimizer plus the true positions of the cars on each approach (what
               connected vehicles could report): the upper bound for any forecast
    policy     a learned policy (policy.py) that imitates 'tracked' from detector inputs
               and the VISU forecast; it decides switch-now / keep every second

KPI: average wait per car at each light it passes (halting time on the approaches into
the lights / car-approach passages), identical for live and baseline runs.

With check=True, VISU runs under an online forecast check (ForecastCheck): an approach
whose forecasts turn out clearly worse than a simple one falls back to the optimizer
without forecast.
"""

import json
import math
import os
import sys
import tempfile
from collections import Counter, deque
from dataclasses import replace
from typing import Dict, List, Optional

import numpy as np
import sumolib
import traci
import traci.constants as tc

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
for _path in (PROJECT_DIR, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import kpis  # noqa: E402
import scenarios  # noqa: E402
from lookahead import LookaheadConfig, decide_lookahead, zone_profile  # noqa: E402
from ports import free_port  # noqa: E402
from pressure_controller import Decision, PressureRules, decide  # noqa: E402
from traffic_features import BIN_SECONDS, GROUPS  # noqa: E402
from src.sumo.actuator import TrafficLightActuator  # noqa: E402

ARTERIAL_DIR = os.path.join(SCRIPT_DIR, "arterial")
APPROACHES = ("n", "s", "e", "w")  # the arterial's approaches; a network.json may name others per light
PRED_BINS = 12
CONTROLLERS = ("visu", "timestral", "optimizer", "tracked", "teacher", "policy", "pressure", "greenwave", "actuated",
               "fixed")
PLAIN = ("greenwave", "actuated", "fixed")  # no decisions from Python
OPTIMIZERS = ("visu", "timestral", "optimizer", "tracked", "teacher")
FORECAST_USERS = ("visu", "policy", "timestral")
# The look-ahead optimizer planning with a forecast: VISU's, or Mistral's pretrained Timestral (forecasters.py)
FORECAST_CONTROLLERS = ("visu", "timestral")
FORECAST_NAMES = {"visu": "VISU", "policy": "VISU", "timestral": "Timestral"}
HOLD_SECONDS = 2.0
# Per approach, per 5 s bin (the VISU arterial model's inputs; arrivals is also its target).
# travel_time is constant: seconds from the far loop to the advance loop at the speed limit.
# upstream_side_queue: stopped cars on the upstream light's two cross approaches (those that
# may turn onto this link).
APPROACH_FEATURES = ("arrivals", "far", "zone_cars", "zone_queue", "green", "upstream_queue", "upstream_green",
                     "travel_time", "upstream_side_queue")
# The learned policy's state (policy_state): per approach the zone (3), lanes, the spillback signal, the
# latest feature row and the first forecast bins; then 3 globals
POLICY_FORECAST_BINS = 8  # forecast bins (40 s) the learned policy reads per approach
POLICY_APPROACH_SIZE = 5 + len(APPROACH_FEATURES) + POLICY_FORECAST_BINS
POLICY_STATE_SIZE = 4 * POLICY_APPROACH_SIZE + 3
# Spillback: a queue that reaches back to the far loop (15 m after the upstream junction) keeps the loop
# occupied. Its smoothed occupancy above SPILL_OCCUPANCY % means the approach is full and about to block
# the junction behind it; the controllers then count SPILL_CARS hidden cars on it.
SPILL_OCCUPANCY = 60.0
SPILL_CARS = 10.0
SPILL_SMOOTHING = 0.3  # weight of the latest second in the occupancy average (~5 s memory)
# Blocked exit: a green approach whose stop-line zone holds a queue that is not moving (its exit is jammed)
# discharges at BLOCKED_SATURATION cars/s in the plan instead of its lanes' rate; None disables the rule
BLOCKED_SATURATION: Optional[float] = 0.05
BLOCKED_SPEED = 0.5  # m/s: mean speed in the zone below which a queue on green counts as blocked
BLOCKED_AFTER = 4.0  # s of green before a standing queue counts as blocked (start-up time)
UNCONTROLLED_ACTUATED = True  # signals we do not control run SUMO's actuated program (fixed-time runs keep fixed)
PERSON_WEIGHT = 1.0  # a person waiting to cross counts like this many cars in the controllers' queues
# The program the controlled lights run underneath our decisions: "0" is the static program (the controller
# alone times the greens); "actuated" lets the gap-out logic of SUMO end a green the controller is not holding.
# The hybrid waits 30-40 % less on the arterial and avoids gridlock in the city, so it is the default for both
# (network.json "base_program" or NetworkRun(base_program=) override it)
BASE_PROGRAMS = {"arterial": "actuated", "city": "actuated"}
FAR_POS = 15.0  # m: the far loop's position on each approach (network.json "far_pos" in newer builds)
GREENWAVE = {"cycle": 60, "greens": {"EW": 32, "NS": 22}}  # tuned on seeds 101-103
# Optimizer settings per controller, tuned on seeds 101-103 (each controller gets its best)
LOOK_DEFAULTS = {
    "optimizer": {"horizon": 20},
    "visu": {"horizon": 25, "forecast_weight": 0.5},
    "timestral": {"horizon": 25, "forecast_weight": 0.5},  # the same optimizer settings as VISU's
    "tracked": {"horizon": 25},
    "teacher": {"horizon": 25},
}
# The teacher of the learned policy: the true positions, but a car beyond the stop-line zone counts
# this much - the weight VISU's forecast cars get. Counted in full, far cars make the plan hold
# greens too long (400 m street, heavy: 2.73 s at full weight, 2.25 s at half; VISU 2.36 s).
TEACHER_BEYOND_WEIGHT = 0.5


def load_network(folder: str = ARTERIAL_DIR) -> dict:
    with open(os.path.join(folder, "network.json")) as f:
        network = json.load(f)
    network["folder"] = folder
    network.setdefault("far_pos", FAR_POS)
    network.setdefault("kind", "arterial")
    network.setdefault("net_file", "arterial.net.xml")
    network.setdefault("det_file", "arterial.det.xml")
    network.setdefault("yellow", 3)
    network.setdefault("base_program", BASE_PROGRAMS.get(network["kind"], "0"))
    return network


def approach_geometry(spec: dict, network: dict, a: str) -> Dict[str, float]:
    """An approach's length, stop-line zone length, far-loop position, speed and lanes (per-approach values
    in network.json override the network's)"""
    ap = spec["approaches"][a]
    return {"length": ap["length"], "zone_length": ap.get("zone_length", network["zone_length"]),
            "far_pos": ap.get("far_pos", network["far_pos"]), "speed": ap.get("speed", network["speed"]),
            "lanes": ap.get("lanes", network["lanes"])}


def travel_times(spec: dict, network: dict) -> Dict[str, float]:
    """Per approach of one light: seconds from the far loop to the advance loop at the speed limit"""
    out = {}
    for a in spec["approaches"]:
        g = approach_geometry(spec, network, a)
        out[a] = max(g["length"] - g["zone_length"] - g["far_pos"], 0.0) / g["speed"]
    return out


def light_groups(spec: dict) -> Dict[str, List[str]]:
    """The light's two phase groups (approaches served together): from network.json, else the arterial's"""
    groups = spec.get("groups")
    return {g: list(members) for g, members in (groups or GROUPS).items()}


def greenwave_plan(network: dict) -> dict:
    """The tuned coordinated fixed-time plan: alternating half-cycle offsets"""
    cycle = GREENWAVE["cycle"]
    offsets = {inter["tl"]: (k * cycle // 2) % cycle for k, inter in enumerate(network["intersections"])}
    return {"offsets": offsets, "greens": dict(GREENWAVE["greens"])}


def phase_groups(network: dict) -> Dict[str, List[Optional[str]]]:
    """For each light, which direction group ('NS'/'EW', None for yellow) each phase gives green"""
    net = sumolib.net.readNet(os.path.join(network["folder"], network["net_file"]), withPrograms=True)
    out = {}
    for inter in network["intersections"]:
        edge_to_a = {a["edge"]: name for name, a in inter["approaches"].items()}
        group_of = {a: g for g, members in light_groups(inter).items() for a in members}
        link_group = {}
        for in_lane, _, index in net.getTLS(inter["tl"]).getConnections():
            a = edge_to_a.get(in_lane.getEdge().getID())
            link_group[index] = group_of.get(a)
        groups = []
        for _, state in inter["phases"]:
            greens = {link_group[i] for i, c in enumerate(state) if c in "Gg" and i in link_group}
            groups.append(greens.pop() if len(greens) == 1 and "y" not in state else None)
        out[inter["tl"]] = groups
    return out


def write_program_file(network: dict, path: str, program: str, offsets: Optional[Dict[str, float]] = None,
                       greens: Optional[Dict[str, float]] = None):
    """
    Static programs with the network's phases, per-light offsets and (optionally) green
    durations per direction group, e.g. greens={'EW': 32, 'NS': 22}
    """
    groups = phase_groups(network) if greens else {}
    blocks = []
    for inter in network["intersections"]:
        offset = (offsets or {}).get(inter["tl"], 0)
        lines = []
        for k, (duration, state) in enumerate(inter["phases"]):
            group = groups.get(inter["tl"], [None] * len(inter["phases"]))[k]
            if greens and group in greens:
                duration = greens[group]
            lines.append(f'        <phase duration="{duration:g}" state="{state}"/>')
        blocks.append(f'    <tlLogic id="{inter["tl"]}" type="static" programID="{program}" offset="{offset:g}">\n'
                      + "\n".join(lines) + "\n    </tlLogic>")
    with open(path, "w") as f:
        f.write("<additional>\n" + "\n".join(blocks) + "\n</additional>\n")


def transition_times(phases: list, phase_groups: list) -> Dict[str, int]:
    """
    Per group, the seconds from the end of its green phase to the next green: the yellow, plus a
    pedestrian clearance phase where the program has one
    """
    out = {}
    n = len(phase_groups)
    for i, group in enumerate(phase_groups):
        if group is None:
            continue
        lost, j = 0, (i + 1) % n
        while phase_groups[j] is None and j != i:
            lost += int(round(float(phases[j][0])))
            j = (j + 1) % n
        out[group] = lost
    return out


class Light:
    """One signalized intersection: its state, stop-line zones and per-bin features"""

    def __init__(self, spec: dict, network: dict):
        self.tl = spec["tl"]
        self.spec = spec
        self.name = spec.get("name", spec["tl"])
        self.approaches: List[str] = list(spec["approaches"])
        self.groups = light_groups(spec)
        self.lanes = network["lanes"]
        geometry = {a: approach_geometry(spec, network, a) for a in self.approaches}
        self.lane_counts = {a: geometry[a]["lanes"] for a in self.approaches}
        # The car lanes of each approach (with sidewalks, lane 0 is the pavement); detectors are numbered
        # 0.. per approach regardless
        self.lane_ids = {a: spec["approaches"][a].get("lane_ids") or
                         [f"{spec['approaches'][a]['edge']}_{i}" for i in range(self.lane_counts[a])]
                         for a in self.approaches}
        self.crossing_groups: Dict[str, str] = spec.get("crossings", {})  # crossing edge -> the group that serves it
        self.min_green: Optional[float] = spec.get("min_green")  # longer than the default when a crossing needs it
        self.zone_lengths = {a: geometry[a]["zone_length"] for a in self.approaches}
        # s for a moving car to cross the stop-line zone at the speed limit
        self.zone_travel = {a: round(geometry[a]["zone_length"] / geometry[a]["speed"], 1) for a in self.approaches}
        self.travel_time = travel_times(spec, network)
        self.edges = {a: spec["approaches"][a]["edge"] for a in self.approaches}
        self.lengths = {a: geometry[a]["length"] for a in self.approaches}
        self.upstream = {a: spec["approaches"][a]["upstream"] for a in self.approaches}
        edge_to_a = {edge: a for a, edge in self.edges.items()}
        self.link_approach = [edge_to_a.get(lane.rsplit("_", 1)[0])
                              for lane in traci.trafficlight.getControlledLanes(self.tl)]
        self.colors = dict.fromkeys(self.approaches, "red")
        self.green_steps = dict.fromkeys(self.approaches, 0)
        self.steps = 0
        self.last_bin: Dict[str, list] = {}
        self.bins: Dict[str, List[list]] = {a: [] for a in self.approaches}
        self.far_occupancy = dict.fromkeys(self.approaches, 0.0)  # smoothed far-loop occupancy, %
        # City lights: the group of each phase index (None for yellow), from the program; the
        # arterial derives the green group from the link colors instead
        self.phase_groups: Optional[List[Optional[str]]] = spec.get("phase_groups")
        # What a switch costs in each direction (yellow, or clearance + yellow at a crossing)
        self.transitions: Optional[Dict[str, int]] = (transition_times(spec["phases"], self.phase_groups)
                                                      if self.phase_groups else None)

    def other_group(self, group: str) -> str:
        return next(g for g in self.groups if g != group)

    def read_colors(self):
        state = traci.trafficlight.getRedYellowGreenState(self.tl)
        for a in self.approaches:
            signals = [c for c, owner in zip(state, self.link_approach) if owner == a]
            self.colors[a] = ("green" if any(c in "Gg" for c in signals)
                              else "yellow" if any(c in "yY" for c in signals) else "red")
        self.steps += 1
        for a in self.approaches:
            if self.colors[a] == "green":
                self.green_steps[a] += 1

    def group_colors(self) -> Dict[str, str]:
        out = {}
        for group, members in self.groups.items():
            colors = [self.colors[a] for a in members]
            out[group] = "green" if "green" in colors else "yellow" if "yellow" in colors else "red"
        return out

    def green_group(self) -> Optional[str]:
        if self.phase_groups is not None:
            phase = traci.trafficlight.getPhase(self.tl)
            return self.phase_groups[phase] if phase < len(self.phase_groups) else None
        greens = [g for g, c in self.group_colors().items() if c == "green"]
        return greens[0] if len(greens) == 1 else None

    def zone(self) -> Dict[str, dict]:
        """Per approach: cars, stopped cars and moving cars in the stop-line zone, and whether the queue
        reaches back to the far loop ('spill')"""
        out = {}
        for a, edge in self.edges.items():
            lanes = range(self.lane_counts[a])
            cars = sum(traci.lanearea.getLastStepVehicleNumber(f"zone_{edge}_{i}") for i in lanes)
            queue = sum(traci.lanearea.getLastStepHaltingNumber(f"zone_{edge}_{i}") for i in lanes)
            occupancy = max(traci.inductionloop.getLastStepOccupancy(f"far_{edge}_{i}") for i in lanes)
            self.far_occupancy[a] += SPILL_SMOOTHING * (max(occupancy, 0.0) - self.far_occupancy[a])
            speed = max(traci.lanearea.getLastStepMeanSpeed(f"zone_{edge}_{i}") for i in lanes) if cars else -1.0
            out[a] = {"cars": cars, "queue": queue, "moving": cars - queue, "speed": speed,
                      "spill": self.far_occupancy[a] >= SPILL_OCCUPANCY}
        return out

    def measure_bin(self, zone: Dict[str, dict]):
        """This light's own detector values for the 5 s bin that just ended"""
        self.last_bin = {}
        for a, edge in self.edges.items():
            lanes = range(self.lane_counts[a])
            arrivals = sum(traci.inductionloop.getLastIntervalVehicleNumber(f"adv_{edge}_{i}") for i in lanes)
            far = sum(traci.inductionloop.getLastIntervalVehicleNumber(f"far_{edge}_{i}") for i in lanes)
            green = self.green_steps[a] / max(self.steps, 1)
            self.last_bin[a] = [arrivals, far, zone[a]["cars"], zone[a]["queue"], green]
        self.green_steps = dict.fromkeys(self.approaches, 0)
        self.steps = 0

    def close_bin(self, lights: Dict[str, "Light"]):
        """
        Store the bin, adding what the upstream light did: its queue and green toward this
        approach, and the queues on its other approaches that feed this link ("side": the
        cars that may turn onto it; by default the approaches outside the upstream approach's group)
        """
        for a in self.approaches:
            up = self.upstream[a]
            if up is None:
                upstream_queue, upstream_green, side_queue = 0.0, 1.0, 0.0
            else:
                upstream = lights[up["tl"]]
                rows = upstream.last_bin
                upstream_queue, upstream_green = rows[up["approach"]][3], rows[up["approach"]][4]
                side = up.get("side")
                if side is None:
                    side = [b for members in upstream.groups.values() if up["approach"] not in members for b in members]
                side_queue = sum(rows[b][3] for b in side)
            self.bins[a].append(self.last_bin[a] + [upstream_queue, upstream_green, self.travel_time[a], side_queue])

    def history(self, n: int) -> Optional[np.ndarray]:
        """The last n bins per approach: [approaches, n, features] in self.approaches order, or None"""
        if len(self.bins[self.approaches[0]]) < n:
            return None
        return np.asarray([self.bins[a][-n:] for a in self.approaches], dtype=np.float32)


class ForecastCheck:
    """
    Online check of VISU at every approach. Each forecast of the cars arriving in the next
    20 s is scored against the advance loop's count once those 20 s have passed, together
    with a simple reference forecast: the far loop's count moved forward by the free-flow
    travel time (the recent average beyond it). An approach whose VISU error over the last
    10 minutes is more than twice the reference's falls back to no forecast; it gets VISU
    back when VISU is at least as accurate as the reference again.

    Why twice: on the held-out training hours of both VISU models, the 10-minute ratio went
    above 2 in under 0.1% of windows, while where the first model failed (links longer or
    slower than it was trained on) it was about 3. A tighter limit (1.2) also switched off
    good forecasts where the reference is nearly exact: with travel times of 20 s and more,
    the far loop has already counted every car due in the next 20 s.
    """

    HORIZON_BINS = 4  # scored forecast: the next 20 s
    WINDOW = 120  # scored forecasts per approach (10 minutes)
    MIN_SCORED = 60  # no verdict before 5 minutes of scores
    OFF_RATIO, ON_RATIO = 2.0, 1.0

    def __init__(self, lights: List["Light"]):
        keys = [(light.tl, a) for light in lights for a in light.approaches]
        self.lags = {(light.tl, a): max(1, math.ceil(light.travel_time[a] / BIN_SECONDS))
                     for light in lights for a in light.approaches}
        self.pending = {k: deque() for k in keys}  # (bins seen when issued, VISU sum, reference sum)
        self.errors = {k: deque(maxlen=self.WINDOW) for k in keys}  # (VISU error, reference error)
        self.trusted = {light.tl: dict.fromkeys(light.approaches, True) for light in lights}
        self.events: List[tuple] = []  # (bin count, tl, approach, trusted, VISU error, reference error)
        self.bins = 0
        self.off_bins = 0
        self.approach_bins = 0

    def reference(self, rows: list, lag: int) -> float:
        """Cars in the next 20 s from the far loop's recent counts and the recent arrivals"""
        recent = sum(r[0] for r in rows[-6:]) / min(len(rows), 6)
        return sum(rows[j - lag][1] if j < lag else recent for j in range(self.HORIZON_BINS))

    def update(self, lights: List["Light"], forecasts: Dict[str, Optional[Dict[str, np.ndarray]]]):
        """Once per bin, after the bin is closed and the new forecasts are made"""
        self.bins += 1
        for light in lights:
            for a in light.approaches:
                key = (light.tl, a)
                rows = light.bins[a]
                pending = self.pending[key]
                while pending and len(rows) - pending[0][0] >= self.HORIZON_BINS:
                    issued, visu, ref = pending.popleft()
                    actual = sum(r[0] for r in rows[issued:issued + self.HORIZON_BINS])
                    self.errors[key].append((abs(visu - actual), abs(ref - actual)))
                fc = forecasts.get(light.tl)
                if fc is not None and len(rows) >= self.lags[key]:
                    pending.append((len(rows), float(np.sum(fc[a][:self.HORIZON_BINS])),
                                    self.reference(rows, self.lags[key])))
                self._judge(light.tl, a)
                self.approach_bins += 1
                self.off_bins += not self.trusted[light.tl][a]

    def _judge(self, tl: str, a: str):
        scores = self.errors[(tl, a)]
        if len(scores) < self.MIN_SCORED:
            return
        visu = sum(e[0] for e in scores) / len(scores)
        ref = sum(e[1] for e in scores) / len(scores)
        trusted = self.trusted[tl][a]
        if trusted and visu > self.OFF_RATIO * ref or not trusted and visu <= self.ON_RATIO * ref:
            self.trusted[tl][a] = not trusted
            self.events.append((self.bins, tl, a, not trusted, round(visu, 2), round(ref, 2)))

    def error_summary(self, tl: str, a: str) -> Optional[tuple]:
        """(VISU error, reference error) over the window, or None before any score"""
        scores = self.errors[(tl, a)]
        if not scores:
            return None
        return sum(e[0] for e in scores) / len(scores), sum(e[1] for e in scores) / len(scores)

    @property
    def off_share(self) -> float:
        """Share of approach-bins during which the forecast was off"""
        return self.off_bins / self.approach_bins if self.approach_bins else 0.0

    def untrusted(self) -> List[tuple]:
        return [(tl, a) for tl, by_a in self.trusted.items() for a, ok in by_a.items() if not ok]


def policy_state(light: "Light", zone: Dict[str, dict], green: str, spent: float, age: int,
                 forecast: Optional[Dict[str, np.ndarray]]) -> np.ndarray:
    """
    What the learned policy sees at one light, as one vector: for each approach (the current
    green group's two first, then the other group's; a group with one approach is padded with
    zeros, extra approaches are dropped) the stop-line zone (cars, queue, moving), its lanes,
    its far-loop occupancy (0-1: the queue reaching back to the upstream junction), its latest
    5 s feature row and the first POLICY_FORECAST_BINS of its forecast; then the seconds of
    green spent, the age of the forecast (s since the bin closed) and whether the green is the
    light's second group (east-west on the arterial)
    """
    groups = light.groups
    order = (list(groups[green]) + [None, None])[:2] + (list(groups[light.other_group(green)]) + [None, None])[:2]
    rows = []
    for a in order:
        if a is None:
            rows.append([0.0] * POLICY_APPROACH_SIZE)
            continue
        last = light.bins[a][-1] if light.bins[a] else [0.0] * len(APPROACH_FEATURES)
        fc = np.zeros(POLICY_FORECAST_BINS)
        if forecast is not None and forecast.get(a) is not None:
            fc = np.asarray(forecast[a][:POLICY_FORECAST_BINS], dtype=np.float32)
        rows.append([zone[a]["cars"], zone[a]["queue"], zone[a]["moving"], light.lane_counts[a],
                     light.far_occupancy[a] / 100.0, *last, *fc])
    return np.concatenate([np.asarray(rows, dtype=np.float32).ravel(),
                           np.asarray([spent, age, float(list(groups).index(green) == 1)], dtype=np.float32)])


class PersonTable:
    """Walking persons: who is waiting at which crossing (one subscription call per step)"""

    VARS = (tc.VAR_ROAD_ID, tc.VAR_SPEED, tc.VAR_NEXT_EDGE, tc.VAR_POSITION)

    def __init__(self, lights: List["Light"]):
        self.crossing_of = {crossing: (light.tl, group) for light in lights
                            for crossing, group in light.crossing_groups.items()}
        self.known = set()
        self.waiting: Counter = Counter()  # (tl, group) -> persons waiting to cross
        self.positions: List[tuple] = []

    def update(self):
        ids = traci.person.getIDList()
        for pid in ids:
            if pid not in self.known:
                traci.person.subscribe(pid, self.VARS)
        self.known = set(ids)
        self.waiting = Counter()
        self.positions = []
        for values in traci.person.getAllSubscriptionResults().values():
            self.positions.append(values[tc.VAR_POSITION])
            if values[tc.VAR_SPEED] < 0.1 and values[tc.VAR_NEXT_EDGE] in self.crossing_of:
                self.waiting[self.crossing_of[values[tc.VAR_NEXT_EDGE]]] += 1


class VehicleTable:
    """Position and speed of every car, per edge, from one subscription call per step"""

    VARS = (tc.VAR_ROAD_ID, tc.VAR_LANEPOSITION, tc.VAR_SPEED)

    def __init__(self):
        self.by_edge: Dict[str, List[tuple]] = {}

    def update(self):
        for vid in traci.simulation.getDepartedIDList():
            traci.vehicle.subscribe(vid, self.VARS)
        self.by_edge = {}
        for values in traci.vehicle.getAllSubscriptionResults().values():
            self.by_edge.setdefault(values[tc.VAR_ROAD_ID], []).append(
                (values[tc.VAR_LANEPOSITION], values[tc.VAR_SPEED]))


def tracked_profile(light: Light, vehicles: VehicleTable, horizon: int, beyond_weight: float = 1.0):
    """
    Queued cars and per-second arrivals at each approach's stop line, from the true car positions;
    a moving car that has not reached the stop-line zone yet counts `beyond_weight`
    """
    queues, arrivals = {}, {}
    for a in light.approaches:
        per_second = np.zeros(horizon)
        queued = 0
        for pos, speed in vehicles.by_edge.get(light.edges[a], ()):
            if speed < 0.1:
                queued += 1
                continue
            distance = light.lengths[a] - pos
            second = int(distance / max(speed, 7.0))
            if second < horizon:
                per_second[second] += beyond_weight if distance > light.zone_lengths[a] else 1.0
        queues[a] = queued
        arrivals[a] = per_second
    return queues, arrivals


class PassageKPI:
    """Average wait per car at each light it passes: halting seconds on approaches / car-approach passages"""

    def __init__(self, edges: List[str]):
        self.edges = edges
        self.halting_seconds = 0.0
        self.passages = set()
        self.times: List[float] = []
        self.avg_wait: List[float] = []

    def update(self, t: float):
        for edge in self.edges:
            self.halting_seconds += traci.edge.getLastStepHaltingNumber(edge)
            for vid in traci.edge.getLastStepVehicleIDs(edge):
                self.passages.add((vid, edge))
        self.times.append(t)
        self.avg_wait.append(self.current_avg_wait)

    @property
    def current_avg_wait(self) -> float:
        return self.halting_seconds / len(self.passages) if self.passages else 0.0


class NetworkRun:
    """One run of the network with the same kind of controller at every light"""

    def __init__(self, controller: str = "pressure", scenario: str = "moderate", seed: int = 1, end: float = 3600,
                 rules: Optional[PressureRules] = None, look: Optional[LookaheadConfig] = None,
                 network: Optional[dict] = None, forecaster=None, with_baselines: bool = True,
                 port: Optional[int] = None, route_file: Optional[str] = None,
                 plan: Optional[dict] = None, record: bool = False, sensors: Optional[dict] = None,
                 check: bool = False, policy=None, record_policy: bool = False,
                 base_program: Optional[str] = None):
        """
        Args:
            controller: one of CONTROLLERS
            scenario: key of scenarios.ARTERIAL_SCENARIOS (ignored if route_file is given)
            seed: SUMO random seed (same seed = same cars)
            end: simulated seconds
            rules / look: settings of the pressure rule / the optimizer
            forecaster: VISU forecaster for 'visu' (loaded if None)
            with_baselines: also run fixed, greenwave and actuated on the same cars
            port: TraCI port (a free one near it is used)
            route_file: custom routes (training data)
            plan: fixed-time plan {'offsets', 'greens'} for 'fixed' (default: the network's program)
            record: go through TraCI even for plain controllers, to record features
            sensors: simulated loop-detector faults, e.g. {'miss': 0.2} (each car counted with
                probability 0.8) or {'dead': ['far']} (those features always read 0); the
                stop-line zones, which the optimizer reads, stay exact
            check: for 'visu', run the online forecast check (ForecastCheck) with fallback
            policy: policy.Policy for 'policy' (loaded from its default file if None)
            record_policy: log, every second at every light, the learned policy's state and
                the decision the teacher (true positions, far cars at TEACHER_BEYOND_WEIGHT) would take
            base_program: the program under the controller's decisions (default: the network's, see BASE_PROGRAMS)
        """
        if controller not in CONTROLLERS:
            raise ValueError(f"controller must be one of {CONTROLLERS}")
        self.controller = controller
        self.network = network or load_network()
        self.scenario = scenario
        self.seed = seed
        self.end = float(end)
        # A moving car crosses the stop-line zone at the speed limit (5.8 s for 80 m at 50 km/h)
        self.rules = rules or PressureRules(use_forecast=False, zone_travel=round(
            self.network["zone_length"] / self.network["speed"], 1))
        self.look = look or LookaheadConfig(min_green=self.rules.min_green, max_green=self.rules.max_green,
                                            yellow=self.network["yellow"], **LOOK_DEFAULTS.get(controller, {}))
        # A light whose four approaches all failed the forecast check runs as the plain optimizer
        self.fallback_look = LookaheadConfig(min_green=self.rules.min_green, max_green=self.rules.max_green,
                                             yellow=self.network["yellow"], **LOOK_DEFAULTS["optimizer"])
        self.use_check = check and controller in FORECAST_CONTROLLERS
        self.check: Optional[ForecastCheck] = None
        self.policy = policy
        self.record_policy = record_policy
        self.base_program = base_program or self.network["base_program"]
        self.teacher_look = LookaheadConfig(min_green=self.rules.min_green, max_green=self.rules.max_green,
                                            yellow=self.network["yellow"], **LOOK_DEFAULTS["teacher"])
        self.policy_states: List[np.ndarray] = []
        self.policy_k1: List[int] = []
        self.saturations: Dict[str, Dict[str, float]] = {}  # per light and approach, from the lane counts (setup)
        self.forecaster = forecaster
        self.with_baselines = with_baselines
        self.port = port
        self.plan = plan
        self.record = record
        self.sensors = sensors
        folder = self.network["folder"]
        self.net_file = os.path.join(folder, self.network["net_file"])
        self.det_file = os.path.join(folder, self.network["det_file"])
        self.route_file = route_file or os.path.join(folder, self.network.get("routes", {}).get(scenario)
                                                     or scenarios.ARTERIAL_SCENARIOS[scenario]["routes"])
        self.actions = []
        self.green_durations = []
        self.lights: List[Light] = []
        self.kpi: Optional[PassageKPI] = None
        self.trip_stats: dict = {}
        self.persons: Optional["PersonTable"] = None
        self.looks: Dict[str, LookaheadConfig] = {}
        self.rules_by_tl: Dict[str, PressureRules] = {}

    # ------------------------------------------------------------------ run

    def run(self) -> dict:
        with tempfile.TemporaryDirectory(prefix="visu_net_", ignore_cleanup_errors=True) as tmp:
            handles = self._start_baselines(tmp) if self.with_baselines else []
            if self.controller in PLAIN and not self.record:
                wait, trips = self._plain_run(tmp)
            else:
                if (self.controller in FORECAST_USERS or self.record_policy) and self.forecaster is None:
                    if self.controller == "timestral":
                        from forecasters import TimestralForecaster
                        self.forecaster = TimestralForecaster()
                    else:
                        from forecasters import VisuArterialForecaster
                        self.forecaster = VisuArterialForecaster()
                if self.controller == "policy" and self.policy is None:
                    from policy import Policy
                    self.policy = Policy()
                wait, trips = self._traci_run(tmp)
            baselines = {h["name"]: kpis.finish_sumo_run(h) for h in handles}
        return {
            "controller": self.controller, "scenario": self.scenario, "seed": self.seed, "wait": wait,
            "trips": trips, "baselines": {n: b["center_wait"] for n, b in baselines.items()},
            "baseline_curves": baselines,
            "actions": dict(Counter(d.kind for _, _, d in self.actions)),
            "forecast_driven": sum(1 for _, _, d in self.actions if d.forecast_driven),
            "greens": (min(self.green_durations), max(self.green_durations)) if self.green_durations else None,
            "curve": (np.asarray(self.kpi.times), np.asarray(self.kpi.avg_wait)) if self.kpi else None,
            "check_off": self.check.off_share if self.check else None,
            "check_events": list(self.check.events) if self.check else [],
            # with pedestrians: mean seconds a walking person lost (mostly waiting at crossings)
            "person_delay": self.trip_stats.get("person_time_loss") if self.network.get("pedestrians") else None,
            "baseline_person_delay": {n: b["stats"].get("person_time_loss") for n, b in baselines.items()}
                                     if self.network.get("pedestrians") else {},
        }

    def program_files(self, controller: str, tmp: str) -> List[str]:
        if controller == "actuated":
            return [os.path.join(self.network["folder"], "actuated.add.xml")]
        if controller == "greenwave":
            path = os.path.join(tmp, "greenwave.add.xml")
            plan = greenwave_plan(self.network)
            write_program_file(self.network, path, "greenwave", plan["offsets"], plan["greens"])
            return [path]
        if controller == "fixed" and self.plan is not None:
            path = os.path.join(tmp, "plan.add.xml")
            write_program_file(self.network, path, "plan", self.plan.get("offsets"), self.plan.get("greens"))
            return [path]
        return []

    def _start_baselines(self, tmp: str) -> List[dict]:
        handles = []
        for name in PLAIN:
            if name == self.controller or (name == "greenwave" and self.network["kind"] != "arterial"):
                continue
            handles.append(kpis.start_sumo_run(name, self.net_file, self.route_file, self.seed, self.end, tmp,
                                               self.network["kpi_edges"],
                                               additional_files=self.program_files(name, tmp)))
        return handles

    def _plain_run(self, tmp: str):
        handle = kpis.start_sumo_run(f"live_{self.controller}", self.net_file, self.route_file, self.seed, self.end,
                                     tmp, self.network["kpi_edges"],
                                     additional_files=self.program_files(self.controller, tmp))
        result = kpis.finish_sumo_run(handle)
        self.trip_stats = result["stats"]
        return result["center_wait"], result["stats"]["trips"]

    def start_sumo(self, tmp: str, gui: bool = False, extra_args: Optional[List[str]] = None):
        """Start SUMO under TraCI with detectors (and the controller's programs)"""
        stats = os.path.join(tmp, "live_stats.xml")
        additional = [self.det_file] + self.program_files(self.controller, tmp)
        if self.controller not in PLAIN and (self.network.get("uncontrolled") or self.base_program == "actuated"):
            additional.append(os.path.join(self.network["folder"], "actuated.add.xml"))
        cmd = [sumolib.checkBinary("sumo-gui" if gui else "sumo"), "-n", self.net_file, "-r", self.route_file,
               "--additional-files", ",".join(additional), "--seed", str(self.seed), "--end", str(self.end),
               "--statistic-output", stats, "--duration-log.statistics", "true", "--no-step-log", "true",
               "--no-warnings", "true"] + (extra_args or [])
        port = free_port(self.port) if self.port else sumolib.miscutils.getFreeSocketPort()
        self._devnull = open(os.devnull, "w")
        traci.start(cmd, port=port, stdout=self._devnull)
        return stats

    def _traci_run(self, tmp: str):
        stats = self.start_sumo(tmp)
        try:
            self.setup()
            while traci.simulation.getTime() < self.end:
                self.step()
        finally:
            traci.close()
            self._devnull.close()
        self.trip_stats = kpis.read_trip_stats(stats)
        return self.kpi.current_avg_wait, self.trip_stats["trips"]

    # ------------------------------------------------------------------ stepping (also used by the GUI demo)

    def setup(self):
        self.lights = [Light(spec, self.network) for spec in self.network["intersections"]]
        self.by_tl = {light.tl: light for light in self.lights}
        self.actuator = TrafficLightActuator(traffic_light_ids=list(self.by_tl), min_green_time=self.rules.min_green,
                                             max_green_time=self.rules.max_green, verbose=False)
        if self.controller == "actuated":
            for tl in self.by_tl:
                traci.trafficlight.setProgram(tl, "actuated")
        elif self.controller not in PLAIN:
            # SUMO activates the last program loaded from an additional file; make the base explicit
            for tl in self.by_tl:
                if traci.trafficlight.getProgram(tl) != self.base_program:
                    traci.trafficlight.setProgram(tl, self.base_program)
        if UNCONTROLLED_ACTUATED and self.controller not in ("fixed", "actuated"):
            for tl in self.network.get("uncontrolled", []):
                traci.trafficlight.setProgram(tl, "actuated")
        self.kpi = PassageKPI(self.network["kpi_edges"])
        self.vehicles = VehicleTable() if self.controller in ("tracked", "teacher") or self.record_policy else None
        self.persons = PersonTable(self.lights) if self.network.get("pedestrians") else None
        self.actuator.min_green_by_tl = {light.tl: light.min_green for light in self.lights if light.min_green}
        # Per-light settings where a crossing needs a longer minimum green or a clearance phase
        self.looks = {light.tl: replace(self.look, min_green=light.min_green or self.look.min_green,
                                        transitions=light.transitions)
                      for light in self.lights if light.min_green or light.transitions}
        self.rules_by_tl = {light.tl: replace(self.rules, min_green=light.min_green) for light in self.lights
                            if light.min_green}
        self._age = 0
        self.forecasts: Dict[str, Optional[Dict[str, np.ndarray]]] = dict.fromkeys(self.by_tl)
        self.zones: Dict[str, Dict[str, dict]] = {}
        self.decisions: Dict[str, Optional[Decision]] = dict.fromkeys(self.by_tl)
        self._greens = {tl: (None, 0.0) for tl in self.by_tl}
        self._marked = {}
        self._sensor_rng = np.random.default_rng(self.seed)
        self.check = ForecastCheck(self.lights) if self.use_check else None
        # Discharge rate per approach: the configured saturation is for 2 lanes
        self.saturations = {light.tl: {a: self.look.saturation * light.lane_counts[a] / 2 for a in light.approaches}
                            for light in self.lights}

    def step(self) -> Dict[str, Optional[Decision]]:
        """Advance one second and let every light decide; returns the decisions marked this step"""
        traci.simulationStep()
        t = traci.simulation.getTime()
        self.kpi.update(t)
        if self.vehicles is not None:
            self.vehicles.update()
        if self.persons is not None:
            self.persons.update()
        new_bin = int(round(t)) % BIN_SECONDS == 0
        for light in self.lights:
            light.read_colors()
            self.zones[light.tl] = light.zone()
            if new_bin:
                light.measure_bin(self.zones[light.tl])
                if self.sensors:
                    self._degrade(light)
        if new_bin:
            for light in self.lights:
                light.close_bin(self.by_tl)
            if self.controller in FORECAST_USERS or self.record_policy:
                self.forecasts = self.forecaster.predict_network(self.lights)
                if self.check is not None:
                    self.check.update(self.lights, self.forecasts)
        self._age = int(round(t)) % BIN_SECONDS

        marked = {}
        for light in self.lights:
            green = light.green_group()
            spent = self.actuator.time_in_phase(light.tl)
            if green is None and self.controller not in PLAIN:
                self._keep_transition(light, spent)
            last_green, last_spent = self._greens[light.tl]
            if last_green is not None and green != last_green:
                self.green_durations.append(last_spent)
            self._greens[light.tl] = (green, spent if green else 0.0)
            if self.controller in PLAIN:
                continue
            decision = self._decide(light, green, spent)
            self.decisions[light.tl] = decision
            marked[light.tl] = self._execute(light.tl, decision, green, t, t - spent)
        return marked

    def _keep_transition(self, light: Light, spent: float):
        """
        A yellow or pedestrian-clearance phase runs its programmed length. On the actuated base
        program SUMO re-times a phase entered through setPhase, which could cut a yellow to a
        second; this restores the remaining time every step.
        """
        phase = traci.trafficlight.getPhase(light.tl)
        if phase >= len(light.spec["phases"]):
            return
        nominal = float(light.spec["phases"][phase][0])
        remaining = self.actuator.time_remaining(light.tl)
        if remaining < nominal - spent - 0.5:
            traci.trafficlight.setPhaseDuration(light.tl, max(nominal - spent, 0.0))

    def _degrade(self, light: Light):
        """Apply the simulated detector faults to the bin the light just measured"""
        miss = self.sensors.get("miss", 0.0)
        dead = [APPROACH_FEATURES.index(name) for name in self.sensors.get("dead", ())]
        for row in light.last_bin.values():
            if miss:
                row[0] = int(self._sensor_rng.binomial(row[0], 1 - miss))
                row[1] = int(self._sensor_rng.binomial(row[1], 1 - miss))
            for i in dead:
                row[i] = 0

    @staticmethod
    def with_spillback(zone: Dict[str, dict], queues: Dict[str, float]) -> Dict[str, float]:
        """Queues as the controllers use them: an approach backed up to its far loop carries SPILL_CARS more"""
        return {a: q + (SPILL_CARS if zone[a].get("spill") else 0.0) for a, q in queues.items()}

    @staticmethod
    def blocked(zone: Dict[str, dict], light: "Light", green: Optional[str], spent: float) -> Dict[str, bool]:
        """Green approaches whose queue is standing still after the start-up time: their exit is jammed"""
        if BLOCKED_SATURATION is None or green is None or spent < BLOCKED_AFTER:
            return {}
        return {a: zone[a]["queue"] >= 2 and 0.0 <= zone[a].get("speed", -1.0) < BLOCKED_SPEED
                for a in light.groups[green]}

    def with_persons(self, light: "Light", queues: Dict[str, float]) -> Dict[str, float]:
        """Persons waiting to cross join the queue of the group that serves their crossing"""
        if self.persons is None or not self.persons.waiting:
            return queues
        out = dict(queues)
        for group, members in light.groups.items():
            n = self.persons.waiting.get((light.tl, group), 0)
            if n and members:
                out[members[0]] += PERSON_WEIGHT * n
        return out

    def _decide(self, light: Light, green: Optional[str], spent: float) -> Decision:
        zone = self.zones[light.tl]
        sat = self.saturations.get(light.tl)  # None: the configured saturation on every approach
        groups = light.groups
        look = self.looks.get(light.tl, self.look)
        rules = self.rules_by_tl.get(light.tl, self.rules)
        blocked = self.blocked(zone, light, green, spent)
        if any(blocked.values()):
            sat = {a: (BLOCKED_SATURATION if blocked.get(a) else (sat[a] if sat else self.look.saturation))
                   for a in light.approaches}
            zone = {a: (dict(z, queue=0, moving=0, cars=0) if blocked.get(a) else z) for a, z in zone.items()}
        if self.record_policy and green is not None:
            known = tracked_profile(light, self.vehicles, self.teacher_look.horizon, TEACHER_BEYOND_WEIGHT)
            teacher_look = replace(self.teacher_look, min_green=look.min_green)
            teacher = decide_lookahead(green, spent, self.with_persons(light, self.with_spillback(zone, known[0])),
                                       known[1], teacher_look, saturations=sat, groups=groups)
            self.policy_states.append(policy_state(light, zone, green, spent, self._age, self.forecasts.get(light.tl)))
            self.policy_k1.append(teacher.k1)
        if self.controller == "pressure":
            spilled = {a: dict(z, queue=z["queue"] + (SPILL_CARS if z.get("spill") else 0.0)) for a, z in zone.items()}
            extra = self.with_persons(light, {a: 0.0 for a in light.approaches})
            spilled = {a: dict(z, queue=z["queue"] + extra[a]) for a, z in spilled.items()}
            return decide(green, spent, spilled, None, rules, groups=groups)
        if self.controller == "policy":
            if green is None:
                return Decision("MAINTAIN", "yellow clearance in progress", "none")
            p, k1 = self.policy.act(policy_state(light, zone, green, spent, self._age, self.forecasts.get(light.tl)))
            if p >= self.policy.threshold:
                if spent >= look.max_green:
                    return Decision("FORCE_SWITCH", f"max green ({look.max_green:.0f} s) reached", "safety", k1=0)
                return Decision("SWITCH", f"policy: switching now (p = {p:.2f})", "switch", k1=0)
            return Decision("EXTEND", f"policy: keeping green (p = {p:.2f}, switch in about {k1:.0f} s)", "none",
                            k1=int(round(k1)))
        local = zone_profile(zone, light.zone_travel, look.horizon)
        local = (self.with_persons(light, self.with_spillback(zone, local[0])), local[1])
        if self.controller == "tracked":
            known = tracked_profile(light, self.vehicles, look.horizon)
        elif self.controller == "teacher":
            known = tracked_profile(light, self.vehicles, look.horizon, TEACHER_BEYOND_WEIGHT)
        elif self.controller in FORECAST_CONTROLLERS and self.forecasts.get(light.tl) is not None:
            inflow = self.forecasts[light.tl]
            if self.check is not None:
                trusted = self.check.trusted[light.tl]
                if not any(trusted.values()):
                    fallback = replace(self.fallback_look, min_green=look.min_green)
                    plain = zone_profile(zone, light.zone_travel, fallback.horizon)
                    return decide_lookahead(green, spent, self.with_persons(light, self.with_spillback(zone, plain[0])),
                                            plain[1], fallback, saturations=sat, groups=groups)
                inflow = {a: f if trusted[a] else np.zeros_like(f) for a, f in inflow.items()}
            known = zone_profile(zone, light.zone_travel, look.horizon, inflow, look.forecast_weight)
        else:
            return decide_lookahead(green, spent, local[0], local[1], look, saturations=sat, groups=groups)
        return decide_lookahead(green, spent, self.with_persons(light, self.with_spillback(zone, known[0])), known[1],
                                look, local=local, saturations=sat, groups=groups)

    def active_forecasts(self) -> Dict[str, Optional[Dict[str, np.ndarray]]]:
        """VISU's forecasts as the controller uses them: None for approaches the check switched off"""
        if self.check is None:
            return self.forecasts
        return {tl: None if fc is None else {a: (f if self.check.trusted[tl][a] else None) for a, f in fc.items()}
                for tl, fc in self.forecasts.items()}

    def _execute(self, tl: str, decision: Decision, green, t, phase_start) -> Optional[Decision]:
        if decision.action in ("SWITCH", "FORCE_SWITCH"):
            if not self.actuator.terminate_green_phase(tl, force=decision.action == "FORCE_SWITCH"):
                decision = Decision("HOLD", "switch refused by the min-green rule", "safety")
        elif green is not None:
            self.actuator.hold_green_phase(tl, HOLD_SECONDS)
        if decision.kind == "none":
            return None
        if decision.kind in ("extend", "safety"):
            if self._marked.get((tl, decision.kind)) == phase_start:
                return None
            self._marked[(tl, decision.kind)] = phase_start
        self.actions.append((t, tl, decision))
        return decision
