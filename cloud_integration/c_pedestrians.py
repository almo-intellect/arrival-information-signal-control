"""
Pedestrian crossings for the Stage-2 streets N-p (plan PLAN_GOOD_PAPER.md, section 6, Stage 2).

N-p are the seven Study-1 streets (base, short, long, slow, fast, mixed, six) rebuilt by c_networks.py with sidewalks, a
crossing over every arm of every signal, and walking areas. This file holds the pedestrian rules, the signal programmes with
crossings, the persons, and the hooks through which every controller honours a pedestrian call. Nothing here has been run in
SUMO yet; the machine test is tests_stage2_networks.py --machine.

THE RULES (the same for every controller)
  1. Crossing signal. A crossing shows green during the green of the vehicle group it runs parallel to: the crossings over the
     north and south arms with the east-west group, the crossings over the east and west arms with the north-south group. It
     shows red during yellow and all-red. (SUMO has no flashing "don't walk": a person who reaches a crossing while it shows
     green starts at once; vehicles of the next green yield to persons still on the crossing, as SUMO's junction model does.)
  2. All-red. ALL_RED = 2 s after every yellow, at every signal of an N-p street.
  3. Push-button call. A person standing (speed < 0.1 m/s) at a crossing whose signal is red registers a call for the group
     that serves that crossing. Persons who reach a crossing while it is green do not call; they walk.
  4. Minimum green on call. A call is served by the next green of its group. That green must last at least
         PED_MIN = ceil(WALK + crossing length / PED_SPEED) s
     for the longest called crossing of the group (crossing length = length of the SUMO crossing, i.e. the width of the road
     crossed). Without a call the vehicle minimum green (10 s) applies. A green that serves no call is never lengthened.
  5. Service. The maximum green of every controller forces a change, so every call is served within one maximum green plus
     the change intervals.

HOW EACH CONTROLLER HONOURS A CALL (controllers live in existing files that are not changed)
  * Look-ahead P0/P1/P2 (campaign_b.RunB and planners_cap), schedule-driven P4 (option S/Q), self-control P3, max-pressure
    (mp:) and every other controller that decides through NetworkRun._decide: wrap the run class with
    make_run_class(base). The wrapper (a) adds ALL_RED to the change interval the planners use (RunB.yellow,
    RunB.corrected.yellow, RunB.before.yellow), (b) while the running green serves a call and is shorter than PED_MIN, raises
    min_green in every configuration the controller reads (corrected, before, rules, look, looks[tl], rules_by_tl[tl]) and
    in the signal actuator (actuator.min_green_by_tl), and (c) turns any SWITCH or FORCE_SWITCH that would end such a green
    early into EXTEND, so the rule holds even for a controller that reads none of those settings.
  * Fixed-time plans (fixed:<cycle>-<share>-<step> and the time-of-day plans of c_tod): pre-timed signals serve the walk in
    every cycle, so every call is served by the next green of its group. programme() makes every green at least PED_MIN of
    its crossings (pedestrian_greens: the time is taken from the other green; if the cycle cannot hold both minima it is
    lengthened by the missing seconds) and inserts the all-red phases. No call logic is needed at run time.
  * Coordinated actuated (coord:) and actuated (act:), SUMO's own actuated logic: programme() inserts the all-red and keeps
    maxDur >= PED_MIN; at run time the Supervisor (TraCI) keeps a green that serves a call running until PED_MIN by
    setPhaseDuration, after which SUMO's gap logic resumes. run_plain() runs these arms (and fixed:) with the Supervisor.
  * Every run reports a pedestrian check (calls, served, greens that ended before PED_MIN while serving a call = violations;
    0 expected) and the person delay (person_delay()).

DESIGN VALUES (lead author, 2026-12-18: "use the primary source's values"; checked against the MUTCD text that day, workflow
wf_9339b7e7-e0a, two agents; the FHWA site did not answer, so the text was read from Internet Archive copies of FHWA's own files:
2009 edition with Revisions 1-3, Section 4E.06; 11th edition, December 2023, with Revision 1 of December 2025, Section 4I.06)
  WALK = 7 s: "the walk interval should be at least 7 seconds" (Guidance; 2009 4E.06 P11 = 11th 4I.06 P11; 4 s allowed as an Option, P12).
  PED_SPEED = 3.5 ft/s = 1.0668 m/s: the walking speed for the pedestrian clearance time, from the curb to the far side of the traveled
     way (Guidance; 2009 4E.06 P07 = 11th 4I.06 P07). The draft's 1.2 m/s (about 4 ft/s) was the superseded 2003 MUTCD value (4E.10);
     the current editions allow up to 4 ft/s only where an extended push-button press is installed (P08 Option, with an R10-32P
     plaque). 1.2 m/s remains the conventional value of the UK Traffic Signs Manual, Chapter 6 (2019), 11.7.1 (not used here).
  PED_MIN = ceil(WALK + crossing / PED_SPEED): 19 s for a 12.8-m crossing (7 + 12.0). Convention: the walk and the whole clearance time
     (flashing DONT WALK) lie inside the vehicle green, so the yellow and the all-red after it form the buffer interval (steady DONT
     WALK before any conflicting release: at least 2 s in the 11th edition, 3 s in 2009, 4I.06 / 4E.06 P04; here yellow + 2 s).
     The MUTCD also allows the clearance to run on into the yellow (P05, Option); that would allow a shorter green, and is not used:
     the convention here is the conservative one. Check of P14 (walk + clearance at 3 ft/s from 6 ft behind the curb to the far side):
     (12.8 + 1.83) / 0.914 = 16.0 s <= 19 s, met.
  ALL_RED = 2 s: the MUTCD sets no value (red clearance by engineering practice, at most 6 s: 11th 4F.17 P13; 2009 4D.26 P15).
     Kept from the plan.
  PED_PER_HOUR = 60 persons per crossing per hour (both directions together), Poisson arrivals, constant over the hour and
     independent of the vehicle demand level: a design choice made here, not taken from a source.
"""
import hashlib
import json
import math
import os
import random
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

WALK = 7.0            # s, walk interval (MUTCD 2009 4E.06 P11 = 11th edition 4I.06 P11, Guidance)
PED_SPEED = 3.5 * 0.3048   # m/s = 3.5 ft/s, clearance walking speed (MUTCD 2009 4E.06 P07 = 11th 4I.06 P07, Guidance); was 1.2
ALL_RED = 2.0         # s after every yellow (plan value; the MUTCD sets no value, at most 6 s)
VEHICLE_MIN_GREEN = 10.0
PED_PER_HOUR = 60.0   # persons per crossing per hour (design choice)
WAIT_SPEED = 0.1      # m/s: a person slower than this in front of a crossing is waiting
WALK_OFFSET = 20.0    # m from the junction where persons start and end their walk
PERSON_SEEDS = tuple(range(101, 106)) + tuple(range(301, 321))   # pilot seeds and the Stage-2 seeds of the plan
ARMS = ("n", "e", "s", "w")
GROUP_OF_ARM = {"n": "NS", "s": "NS", "e": "EW", "w": "EW"}       # the vehicle group whose approach lies on the arm
CROSSING_GROUP = {"n": "EW", "s": "EW", "e": "NS", "w": "NS"}     # the group a crossing over that arm runs parallel to
# Corner at which the sidewalk of each outgoing edge meets the junction (driving on the right): the edge leaving to the
# north has its sidewalk on its east side, and so on. A crossing over an arm joins the two corners on either side of it.
CORNER_OF_OUT = {"n": "NE", "w": "NW", "s": "SW", "e": "SE"}
CROSSING_CORNERS = {"n": ("w", "n"), "w": ("w", "s"), "s": ("s", "e"), "e": ("e", "n")}   # arm -> the two outgoing arms


def ped_min_green(length: float, walk: float = WALK, speed: float = PED_SPEED) -> int:
    """Minimum green on call for a crossing of `length` m: walk + clearance, rounded up to the second"""
    return int(math.ceil(walk + length / speed - 1e-9))


def rules_of(network: dict) -> Optional[dict]:
    """The pedestrian rules of a network (None for streets without crossings)"""
    return network.get("pedestrian_rules")


def all_red(network: dict) -> float:
    rules = rules_of(network)
    return float(rules["all_red"]) if rules else 0.0


def lost_per_change(network: dict) -> float:
    """Seconds from the end of one green to the start of the next: yellow plus all-red"""
    return float(network["intersections"][0]["phases"][1][0]) + all_red(network)


# ------------------------------------------------------------------ signal programmes with crossings (used by c_networks)

def compose_phases(links: List[dict], edge_arm: Dict[str, str], crossing_arm: Dict[str, str], green: Dict[str, float],
                   yellow: float, red: float, order=("NS", "EW")) -> List[Tuple[float, str]]:
    """
    The base programme of one signal from its link table.

    links: one entry per link index: {"index", "kind": "vehicle" | "crossing", "from": edge, "dir": s/r/l/t, "crossing": id}
    edge_arm: approach edge -> arm (n/e/s/w); crossing_arm: crossing id -> the arm it crosses
    green: group -> green duration of the base programme; yellow: s; red: all-red s (0: no all-red phase)
    Green of a group: its straight and right-turn links 'G', its left turns and turnarounds 'g' (they yield, as in the
    programmes netconvert writes for these streets), the crossings parallel to the group 'G'; everything else 'r'.
    """
    n = 1 + max(link["index"] for link in links)
    owner: List[Optional[Tuple[str, str]]] = [None] * n
    for link in links:
        if link["kind"] == "vehicle":
            arm = edge_arm.get(link["from"])
            if arm is None:
                raise ValueError(f"link {link['index']} comes from {link['from']}, which is no approach")
            owner[link["index"]] = ("vehicle", GROUP_OF_ARM[arm], link.get("dir", "s"))
        else:
            owner[link["index"]] = ("crossing", CROSSING_GROUP[crossing_arm[link["crossing"]]], "")
    if any(o is None for o in owner):
        raise ValueError(f"link indices without a link: {[i for i, o in enumerate(owner) if o is None]}")

    def state(group, kind):
        out = []
        for what, g, d in owner:
            if g != group:
                out.append("r")
            elif kind == "green":
                out.append(("g" if d in ("l", "L", "t") else "G") if what == "vehicle" else "G")
            else:   # yellow: vehicles amber, crossings already red
                out.append("y" if what == "vehicle" else "r")
        return "".join(out)

    phases = []
    for group in order:
        phases.append((float(green[group]), state(group, "green")))
        phases.append((float(yellow), state(group, "yellow")))
        if red > 0:
            phases.append((float(red), "r" * n))
    return phases


def phase_groups_of(phases: List[Tuple[float, str]], links: List[dict], edge_arm: Dict[str, str]) -> List[Optional[str]]:
    """Group that each phase gives green to (None for yellow and all-red), from the vehicle links"""
    group_of = {link["index"]: GROUP_OF_ARM[edge_arm[link["from"]]] for link in links if link["kind"] == "vehicle"}
    out = []
    for _, state in phases:
        greens = {group_of[i] for i, c in enumerate(state) if c in "Gg" and i in group_of}
        out.append(greens.pop() if len(greens) == 1 and "y" not in state else None)
    return out


# ------------------------------------------------------------------ persons

def person_seed(network_name: str, seed: int) -> int:
    return int(hashlib.sha256(f"persons|{network_name}|{seed}".encode()).hexdigest()[:16], 16)


def crossing_walks(spec: dict) -> Dict[str, Tuple[str, str]]:
    """arm -> (outgoing edge on one side of the crossing, outgoing edge on the other side) at one signal"""
    out_edge = {a: spec["approaches"][a]["out_edge"] for a in ARMS}
    return {arm: (out_edge[x], out_edge[y]) for arm, (x, y) in CROSSING_CORNERS.items()}


def persons(network: dict, network_name: str, seed: int, rate: float = PED_PER_HOUR, hours: float = 1.0) -> List[tuple]:
    """
    Persons crossing at every signal: per crossing a Poisson process of `rate` persons per hour, each walking from one corner
    (WALK_OFFSET m along the outgoing edge of one arm) over the crossing to the other corner, in a random direction.
    Returns (depart, id, from edge, to edge) sorted by departure time; the same network name and seed always give the same list.
    """
    rng = random.Random(person_seed(network_name, seed))
    end, out = 3600.0 * hours, []
    for spec in network["intersections"]:
        for arm, (one, other) in crossing_walks(spec).items():
            t, k = 0.0, 0
            while True:
                t += rng.expovariate(rate / 3600.0)
                if t >= end:
                    break
                a, b = (one, other) if rng.random() < 0.5 else (other, one)
                out.append((round(t, 2), f"p_{spec['tl']}_{arm}_{k}", a, b))
                k += 1
    out.sort()
    return out


def write_persons(path: str, network: dict, network_name: str, seed: int, rate: float = PED_PER_HOUR, hours: float = 1.0) -> int:
    rows = persons(network, network_name, seed, rate, hours)
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             f"<!-- Persons of {network_name}, seed {seed}: {rate:g} per crossing per hour (c_pedestrians.persons). -->",
             "<routes>", '    <vType id="walker" vClass="pedestrian"/>']
    for depart, pid, a, b in rows:
        lines.append(f'    <person id="{pid}" depart="{depart:.2f}" departPos="{WALK_OFFSET:g}" type="walker">'
                     f'<walk from="{a}" to="{b}" arrivalPos="{WALK_OFFSET:g}"/></person>')
    lines.append("</routes>")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return len(rows)


def person_file(network: dict, seed: int) -> str:
    """The stored person file of an N-p street (written by c_networks.py --build)"""
    path = os.path.join(network["folder"], "persons", f"persons_{seed}.rou.xml")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path}: persons are written for seeds {PERSON_SEEDS[0]}-{PERSON_SEEDS[-1]} by c_networks.py --build")
    return path


def route_files(vehicle_routes: str, network: dict, seed: int) -> str:
    """The -r argument of a run on an N-p street: vehicles and persons (SUMO reads a comma-separated list)"""
    return vehicle_routes + "," + person_file(network, seed) if rules_of(network) else vehicle_routes


def person_delay(trip_file: str, warm: float) -> dict:
    """Persons that should have started after the warm-up: mean time lost while walking (mostly waiting at crossings)"""
    loss, finished, count, duration = [], 0, 0, []
    for _, e in ET.iterparse(trip_file):
        if e.tag != "personinfo":
            continue
        if float(e.get("depart", -1)) >= warm:
            walks = e.findall("walk")
            count += 1
            done = bool(walks) and all(float(w.get("arrival", -1)) >= 0 for w in walks)
            finished += done
            if done:
                loss.append(sum(max(float(w.get("timeLoss", 0.0)), 0.0) for w in walks))
                duration.append(sum(float(w.get("duration", 0.0)) for w in walks))
        e.clear()
    if not count:
        return {"persons": 0}
    loss.sort()
    return {"persons": count, "finished": finished, "delay": sum(loss) / len(loss) if loss else None,
            "delay_p95": loss[min(len(loss) - 1, int(0.95 * len(loss)))] if loss else None,
            "duration": sum(duration) / len(duration) if duration else None}


# ------------------------------------------------------------------ calls (pure logic, used by both hooks)

class CallBook:
    """
    Push-button calls and the minimum green they impose, per signal. Pure Python: observe() is fed, once per second and per
    signal, with the group that has green (None in yellow and all-red), the seconds it has had it, and the persons waiting
    per group (at crossings served by that group). The feed is TraCI reads: a read at time `now` shows second now - 1, so a
    green first seen gone at `now` ran from its start (now - spent at its first read, exact) to second now - 2, i.e.
    now - 1 - start seconds (corrected 2026-12-18, review wf_d0767235-d16: it was measured 1 s too long, so a green 1 s short
    of PED_MIN was not counted). Call waits are differences of two reads and need no correction.
    """

    def __init__(self, ped_min: Dict[Tuple[str, str], float]):
        self.ped_min = dict(ped_min)          # (tl, group) -> PED_MIN of its longest crossing
        self.pending: Dict[Tuple[str, str], float] = {}   # (tl, group) -> time of the first call not yet served
        self.serving: Dict[str, Tuple[str, float, float]] = {}   # tl -> (group, required green, start of that green)
        self.last: Dict[str, Optional[str]] = {}
        self.calls = self.served = self.violations = 0
        self.waits: List[float] = []
        self.short: List[tuple] = []

    def observe(self, tl: str, green: Optional[str], spent: float, now: float, waiting: Dict[str, int]):
        last = self.last.get(tl)
        if green != last:
            if tl in self.serving:                      # a green that served a call has ended: check its length
                group, need, start = self.serving.pop(tl)
                length = now - 1 - start                # the read at `now` shows second now - 1 (see the class text)
                if length + 0.5 < need:
                    self.violations += 1
                    self.short.append((tl, group, round(start, 1), round(length, 1), need))
            if green is not None:
                first = self.pending.pop((tl, green), None)
                if first is not None:
                    self.serving[tl] = (green, self.ped_min[(tl, green)], now - spent)
                    self.served += 1
                    self.waits.append(now - first)
        self.last[tl] = green
        for group, n in waiting.items():
            if n > 0 and group != green and (tl, group) not in self.pending:
                self.pending[(tl, group)] = now
                self.calls += 1

    def need(self, tl: str, green: Optional[str]) -> Optional[float]:
        """Required length of the running green if it serves a call, else None"""
        s = self.serving.get(tl)
        return s[1] if s is not None and green is not None and s[0] == green else None

    def summary(self) -> dict:
        w = sorted(self.waits)
        return {"calls": self.calls, "served": self.served, "violations": self.violations, "pending_at_end": len(self.pending),
                "call_wait_mean": sum(w) / len(w) if w else None, "call_wait_max": w[-1] if w else None, "short": self.short[:20]}


def ped_minima(network: dict) -> Dict[Tuple[str, str], float]:
    return {(spec["tl"], g): float(s) for spec in network["intersections"] for g, s in spec.get("ped_min_green", {}).items()}


class PersonWatch:
    """Persons waiting in front of a crossing (TraCI; one subscription per person, as network_sim.PersonTable)"""

    def __init__(self, network: dict):
        import traci.constants as tc
        self.tc = tc
        self.vars = (tc.VAR_SPEED, tc.VAR_NEXT_EDGE)
        self.crossing_of = {cid: (spec["tl"], group) for spec in network["intersections"]
                            for cid, group in spec.get("crossings", {}).items()}
        self.known = set()
        self.waiting: Dict[str, Counter] = {}
        self.time = None

    def update(self, now: float):
        import traci
        if now == self.time:
            return
        self.time = now
        ids = traci.person.getIDList()
        for pid in ids:
            if pid not in self.known:
                traci.person.subscribe(pid, self.vars)
        self.known = set(ids)
        self.waiting = {}
        for values in traci.person.getAllSubscriptionResults().values():
            target = self.crossing_of.get(values.get(self.tc.VAR_NEXT_EDGE))
            if target is not None and values.get(self.tc.VAR_SPEED, 1.0) < WAIT_SPEED:
                self.waiting.setdefault(target[0], Counter())[target[1]] += 1


# ------------------------------------------------------------------ hook 1: controllers that decide through NetworkRun._decide

def make_run_class(base):
    """
    Subclass of a run class (campaign_b.make_run_class() or any subclass of it, e.g. a P2/P3 run class) that applies the
    pedestrian rules on networks with "pedestrian_rules"; on other networks it behaves exactly as `base`.
    """
    from pressure_controller import Decision

    class PedestrianRun(base):
        ped_book: Optional[CallBook] = None

        def setup(self):
            super().setup()
            rules = rules_of(self.network)
            if not rules:
                return
            extra = float(rules["all_red"])
            self.ped_book, self.ped_watch = CallBook(ped_minima(self.network)), PersonWatch(self.network)
            self.ped_static_min = dict(self.actuator.min_green_by_tl)   # per-light minima the network itself sets (none on N-p)
            if hasattr(self, "yellow"):              # RunB: the change interval of the corrected planner
                self.yellow = float(self.yellow) + extra
            for name in ("corrected", "before"):
                cfg = getattr(self, name, None)
                if cfg is not None:
                    setattr(self, name, replace(cfg, yellow=int(round(cfg.yellow + extra))))

        def _decide(self, light, green, spent):
            if self.ped_book is None:
                return super()._decide(light, green, spent)
            import traci
            now = traci.simulation.getTime()
            self.ped_watch.update(now)
            self.ped_book.observe(light.tl, green, spent, now, self.ped_watch.waiting.get(light.tl, {}))
            need = self.ped_book.need(light.tl, green)
            if need is None or spent >= need:
                if light.tl in self.ped_static_min:
                    self.actuator.min_green_by_tl[light.tl] = self.ped_static_min[light.tl]
                else:
                    self.actuator.min_green_by_tl.pop(light.tl, None)
                return super()._decide(light, green, spent)
            self.actuator.min_green_by_tl[light.tl] = need
            saved = {}
            for name in ("corrected", "before", "rules", "look"):
                cfg = getattr(self, name, None)
                if cfg is not None and hasattr(cfg, "min_green"):
                    saved[name] = cfg
                    setattr(self, name, replace(cfg, min_green=max(cfg.min_green, need)))
            per_light = {}
            for name in ("looks", "rules_by_tl"):
                table = getattr(self, name, None)
                if table and light.tl in table:
                    per_light[name] = table[light.tl]
                    table[light.tl] = replace(table[light.tl], min_green=max(table[light.tl].min_green, need))
            try:
                decision = super()._decide(light, green, spent)
            finally:
                for name, cfg in saved.items():
                    setattr(self, name, cfg)
                for name, cfg in per_light.items():
                    getattr(self, name)[light.tl] = cfg
            if decision.action in ("SWITCH", "FORCE_SWITCH"):
                self.ped_overrides = getattr(self, "ped_overrides", 0) + 1
                return Decision("EXTEND", f"pedestrian minimum green on call ({need:.0f} s)", "none")
            return decision

        def _traci_run(self, tmp):
            out = super()._traci_run(tmp)   # the trip file is deleted when run() returns: read the persons now
            self.persons_after = person_delay(self.trip_file, getattr(self, "warm", 600.0)) if self.ped_book is not None else None
            return out

        def ped_summary(self) -> Optional[dict]:
            if self.ped_book is None:
                return None
            return dict(self.ped_book.summary(), overrides=getattr(self, "ped_overrides", 0))

    return PedestrianRun


# ------------------------------------------------------------------ hook 2: SUMO's own programmes (fixed, coord, act)

def pedestrian_greens(cycle: float, ew: float, ns: float, ped_ew: float, ped_ns: float, min_green: float = VEHICLE_MIN_GREEN):
    """
    Greens of a pre-timed or coordinated plan that respect the pedestrian minima: each green is raised to the minimum of the
    crossings it serves, the time being taken from the other green; if the cycle cannot hold both minima, it is lengthened by
    the missing seconds. Returns (cycle, ew, ns); unchanged when both greens already suffice.
    """
    need_ew, need_ns, total = max(ped_ew, min_green), max(ped_ns, min_green), ew + ns
    if need_ew + need_ns > total:
        return cycle + need_ew + need_ns - total, need_ew, need_ns
    if ns < need_ns:
        ew, ns = total - need_ns, need_ns
    if ew < need_ew:
        ew, ns = need_ew, total - need_ew
    return cycle, ew, ns


def offsets(network: dict, cycle: float, step: float) -> List[int]:
    """standard.offsets, but valid for a single signal (standard.offsets divides by zero there)"""
    n = len(network["intersections"])
    if n == 1:
        return [0]
    import standard
    return standard.offsets(network, cycle, step)


def programme(network: dict, arm: str, path: str) -> str:
    """
    standard.programme for Stage-2 networks: the same arms (fixed:, coord:, act:) and the same timing rules, plus the all-red
    phases and the pedestrian minimum greens of N-p streets; on networks without crossings it writes the same programmes as
    standard.programme (and also works for a single signal). Phase 0 is the main street's green, as in standard.py.
    """
    import standard
    kind, rest = arm.split(":")
    v = rest.split("-")
    red = all_red(network)
    lines = ["<additional>"]
    for k, inter in enumerate(network["intersections"]):
        phases = inter["phases"]
        groups = inter.get("phase_groups")
        if groups is None:
            import network_sim as ns_
            groups = ns_.phase_groups(network)[inter["tl"]]
        e, n = groups.index("EW"), groups.index("NS")
        y = [int(phases[(x + 1) % len(phases)][0]) for x in (e, n)]
        state = {"E": phases[e][1], "Ey": phases[(e + 1) % len(phases)][1], "N": phases[n][1], "Ny": phases[(n + 1) % len(phases)][1]}
        allred = "r" * len(phases[e][1])
        ped = inter.get("ped_min_green", {})
        tail = {a: [f'<phase duration="{y["EN".index(a)]}" state="{state[a + "y"]}"/>']
                + ([f'<phase duration="{red:g}" state="{allred}"/>'] if red > 0 else []) for a in "EN"}
        if kind in ("fixed", "coord"):
            cycle, share, step = int(v[0]), float(v[1]), float(v[2])
            ew, cross = standard.greens(cycle, share, sum(y) + 2 * red)
            if ped:
                cycle, ew, cross = pedestrian_greens(cycle, ew, cross, ped["EW"], ped["NS"])
            off = offsets(network, cycle, step)[k]
        if kind == "fixed":
            lines.append(f'<tlLogic id="{inter["tl"]}" type="static" programID="std" offset="{off}">')
            lines += [f'<phase duration="{ew:g}" state="{state["E"]}"/>'] + tail["E"]
            lines += [f'<phase duration="{cross:g}" state="{state["N"]}"/>'] + tail["N"]
        elif kind == "coord":
            lines.append(f'<tlLogic id="{inter["tl"]}" type="actuated" programID="std" offset="{off}">')
            lines += ['<param key="coordinated" value="true"/>', f'<param key="cycleTime" value="{cycle:g}"/>', f'<param key="max-gap" value="{v[3]}"/>',
                      '<param key="jam-threshold" value="30"/>']
            lines.append(f'<phase duration="{ew:g}" minDur="{standard.MIN_GREEN}" maxDur="{2 * cycle:g}" state="{state["E"]}" earliestEnd="{ew:g}" latestEnd="{ew:g}"/>')
            lines += tail["E"]
            lines.append(f'<phase duration="{cross:g}" minDur="{standard.MIN_GREEN}" maxDur="{cross:g}" state="{state["N"]}"/>')
            lines += tail["N"]
        elif kind == "act":
            lines.append(f'<tlLogic id="{inter["tl"]}" type="actuated" programID="std" offset="0">')
            lines += [f'<param key="max-gap" value="{v[1]}"/>', '<param key="jam-threshold" value="30"/>']
            for a, g in (("E", "EW"), ("N", "NS")):
                top = max(float(v[0]), float(ped.get(g, 0)))
                lines.append(f'<phase duration="30" minDur="{standard.MIN_GREEN}" maxDur="{top:g}" state="{state[a]}"/>')
                lines += tail[a]
        else:
            raise ValueError(f"unknown arm {arm}")
        lines.append("</tlLogic>")
    with open(path, "w") as f:
        f.write("\n".join(lines + ["</additional>"]))
    return path


class Supervisor:
    """
    Pedestrian calls under SUMO's own programmes (TraCI). Each second: reads which group has green at every signal (from the
    link colours), registers calls, and keeps a green that serves a call running until its PED_MIN (setPhaseDuration). With
    extend=False it only records (fixed-time plans, whose greens are already long enough by construction).
    """

    def __init__(self, network: dict, extend: bool = True):
        self.network, self.extend = network, extend
        self.book, self.watch = CallBook(ped_minima(network)), PersonWatch(network)
        self.link_groups = {spec["tl"]: spec["link_groups"] for spec in network["intersections"]}
        self.extensions = 0

    def green_of(self, tl: str, state: str) -> Optional[str]:
        groups = {g for g, c in zip(self.link_groups[tl], state) if g is not None and c in "Gg"}
        return groups.pop() if len(groups) == 1 and "y" not in state.lower() else None

    def step(self):
        import traci
        now = traci.simulation.getTime()
        self.watch.update(now)
        for tl in self.link_groups:
            green = self.green_of(tl, traci.trafficlight.getRedYellowGreenState(tl))
            spent = traci.trafficlight.getSpentDuration(tl)
            self.book.observe(tl, green, spent, now, self.watch.waiting.get(tl, {}))
            need = self.book.need(tl, green)
            # a main-street green held by c_tod._CoordChange at a change of plan runs SUMO's one-phase 'online' programme, whose spent
            # time restarts every second; the hold keeps the pedestrian minimum itself, so it is not extended (review, 2026-12-18)
            if self.extend and need is not None and spent < need and traci.trafficlight.getProgram(tl) != "online":
                remaining = traci.trafficlight.getNextSwitch(tl) - now
                if remaining < need - spent:
                    traci.trafficlight.setPhaseDuration(tl, need - spent)
                    self.extensions += 1

    def summary(self) -> dict:
        return dict(self.book.summary(), extensions=self.extensions)


def run_plain(job, network: dict, vehicle_routes: str, warm: float = 600.0, end: float = 3600.0) -> dict:
    """
    One run of a SUMO programme (fixed:, coord:, act:) on any Stage-2 network, written by programme(); returns the measures of
    standard.run_plain, and on N-p streets also the person delay and the pedestrian check (persons added to the routes, the
    Supervisor keeping called greens to PED_MIN). job = (arm, condition, scenario, seed).
    """
    import tempfile
    import sumolib
    import traci
    import campaign_b as b
    arm, name, scenario, seed = job
    started, peds = time.time(), rules_of(network) is not None
    with tempfile.TemporaryDirectory(prefix="stage2_plain_", ignore_cleanup_errors=True) as tmp:
        trips = os.path.join(tmp, "trips.xml")
        cmd = [sumolib.checkBinary("sumo"), "-n", os.path.join(network["folder"], network["net_file"]),
               "-r", route_files(vehicle_routes, network, seed), "--additional-files", programme(network, arm, os.path.join(tmp, "p.add.xml")),
               "--seed", str(seed), "--begin", "0", "--end", str(end), "--step-length", "1.0", "--no-step-log", "true",
               "--no-warnings", "true", "--tripinfo-output", trips, "--tripinfo-output.write-unfinished", "true",
               "--tripinfo-output.write-undeparted", "true"]
        guard = None
        if peds:
            traci.start(cmd)
            try:
                for tl in (spec["tl"] for spec in network["intersections"]):
                    if traci.trafficlight.getProgram(tl) != "std":
                        traci.trafficlight.setProgram(tl, "std")
                guard = Supervisor(network, extend=not arm.startswith("fixed:"))
                while traci.simulation.getTime() < end:
                    traci.simulationStep()
                    guard.step()
            finally:
                traci.close()
        else:
            import subprocess
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        after = b.trips_after(trips, warm)
        persons_ = person_delay(trips, warm) if peds else None
    out = {"arm": arm, "condition": name, "scenario": scenario, "seed": seed, "after": after,
           "seconds": round(time.time() - started, 1), "finished": round(time.time())}
    if peds:
        out.update(persons=persons_, pedestrian_check=guard.summary())
    return out


# ------------------------------------------------------------------ demand

def capacity_plan(network: dict, percent: float, hours: int = 1) -> dict:
    """
    campaign_b.capacity_plan with the all-red counted as lost time: degree of saturation `percent` with the best split of a
    90-s cycle whose changes each lose yellow + all-red + start-up - yellow still used. The same formula as
    campaign_b.capacity_plan, which it equals exactly on streets without all-red (tested), so a runner may install it in
    place of campaign_b.capacity_plan (campaign_b.capacity_plan = c_pedestrians.capacity_plan). Whether the N-p streets
    define their demand levels with the all-red is a decision of the protocol (CAMPAIGN_C).
    """
    import campaign_b as b
    red = all_red(network)
    rate, loss, clear = b.discharge(network["speed"])
    yellow = float(network["intersections"][0]["phases"][1][0])
    share = 1 - 2 * (yellow + red + loss - clear) / 90.0
    lanes = [[network["intersections"][0]["approaches"][a].get("lanes", network["lanes"]) for a in pair] for pair in (("e", "w"), ("n", "s"))]
    cross = percent / 100 * share * rate / (3.0 / min(lanes[0]) + 1.0 / min(lanes[1]))
    step = lambda r: [(b_ + shift, e + shift, f * r) for shift in range(0, 3600 * hours, 3600) for b_, e, f in ((0, 600, 0.6), (600, 2700, 1.0), (2700, 3600, 0.6))]
    return {"eb": step(3 * cross), "wb": step(3 * cross), "cross": step(cross)}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Pedestrian rules of the Stage-2 N-p streets")
    p.add_argument("--show", help="network folder: print its pedestrian minima and crossings")
    a = p.parse_args()
    if a.show:
        with open(os.path.join(a.show, "network.json")) as f:
            net = json.load(f)
        print(json.dumps({"rules": rules_of(net), "minima": {f"{k[0]}|{k[1]}": v for k, v in ped_minima(net).items()}}, indent=1))
